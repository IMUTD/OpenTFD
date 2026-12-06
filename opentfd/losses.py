"""Session losses. Each term is averaged inside a class or a head, then across them."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def supervised_contrastive(z1: torch.Tensor, z2: torch.Tensor, y: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    features = F.normalize(torch.cat([z1, z2], dim=0), dim=-1)
    labels = torch.cat([y, y], dim=0)
    similarity = features @ features.T / temperature
    similarity = similarity.masked_fill(torch.eye(features.shape[0], dtype=torch.bool, device=features.device), float("-inf"))
    log_denominator = torch.logsumexp(similarity, dim=-1)
    class_losses = []
    for class_id in labels.unique():
        members = (labels == class_id).nonzero(as_tuple=False).flatten()
        if members.numel() < 2:
            continue
        anchor_losses = []
        for anchor in members.tolist():
            positives = members[members != anchor]
            log_numerator = torch.logsumexp(similarity[anchor, positives], dim=0)
            anchor_losses.append(log_denominator[anchor] - log_numerator)
        class_losses.append(torch.stack(anchor_losses).mean())
    if not class_losses:
        return features.sum() * 0.0
    return torch.stack(class_losses).mean()


def class_mean_ce(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    per_sample = F.cross_entropy(logits, y, reduction="none")
    class_losses = [per_sample[y == class_id].mean() for class_id in y.unique()]
    return torch.stack(class_losses).mean()


def prototype_loss(z_views: torch.Tensor, y: torch.Tensor, prototypes: torch.Tensor) -> torch.Tensor:
    """z_views is [V, N, D] and already L2-normalized. prototypes[c] is fixed."""
    class_losses = []
    for class_id in y.unique():
        mask = y == class_id
        cosine = (z_views[:, mask] * prototypes[int(class_id)]).sum(dim=-1)
        class_losses.append((1.0 - cosine).mean())
    return torch.stack(class_losses).mean()


def pair_loss(logits: torch.Tensor, partner: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Group the arrival windows by the current argmax, then average those groups."""
    if not bool(valid.any()):
        return logits.sum() * 0.0
    probabilities = torch.softmax(logits, dim=-1)
    per_sample = -(probabilities * partner).sum(dim=-1).clamp_min(1e-8).log()
    groups = []
    heads = logits.argmax(dim=-1)
    for head in heads[valid].unique():
        mask = valid & (heads == head)
        groups.append(per_sample[mask].mean())
    return torch.stack(groups).mean()


def entropy_loss(logits: torch.Tensor) -> torch.Tensor:
    """KL of the head-averaged softmax to the uniform distribution over every head."""
    probabilities = torch.softmax(logits, dim=-1)
    heads = logits.argmax(dim=-1)
    averaged = torch.stack([probabilities[heads == head].mean(dim=0) for head in heads.unique()], dim=0).mean(dim=0)
    log_q = averaged.clamp_min(1e-8).log()
    return (averaged * log_q).sum() + math.log(averaged.numel())
