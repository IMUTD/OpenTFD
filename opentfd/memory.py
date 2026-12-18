"""MES: repeatedly keep the point farthest from the running mean of an L2 embedding."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def embed_numpy(encoder, x: np.ndarray, device: torch.device, batch_size: int = 256) -> torch.Tensor:
    encoder.eval()
    parts = []
    for start in range(0, len(x), batch_size):
        batch = torch.as_tensor(x[start : start + batch_size], dtype=torch.float32, device=device)
        parts.append(F.normalize(encoder(batch), dim=-1))
    return torch.cat(parts, dim=0)


def mes_indices(features: torch.Tensor, quota: int, mode: str = "far", rng=None) -> np.ndarray:
    count = features.shape[0]
    quota = min(int(quota), count)
    if quota >= count:
        return np.arange(count, dtype=np.int64)
    if mode == "random":
        picker = rng if rng is not None else np.random.RandomState(0)
        return np.asarray(picker.choice(count, size=quota, replace=False), dtype=np.int64)
    mean = F.normalize(features.mean(dim=0), dim=0)
    chosen = torch.zeros(count, dtype=torch.bool, device=features.device)
    running = torch.zeros(features.shape[1], device=features.device, dtype=features.dtype)
    selected = []
    for k in range(1, quota + 1):
        candidate = (running.unsqueeze(0) + features) / k
        distance = (candidate - mean).pow(2).sum(dim=-1)
        if mode == "near":
            distance = distance.masked_fill(chosen, float("inf"))
            pick = int(distance.argmin())
        else:
            distance = distance.masked_fill(chosen, float("-inf"))
            pick = int(distance.argmax())
        selected.append(pick)
        chosen[pick] = True
        running = running + features[pick]
    return np.asarray(selected, dtype=np.int64)


def select_memory(encoder, x: np.ndarray, y: np.ndarray, n_classes: int, total_slots: int, device: torch.device, batch_size: int = 256):
    quota = max(1, math.ceil(total_slots / n_classes))
    features = embed_numpy(encoder, x, device, batch_size)
    kept_x = []
    kept_y = []
    for class_id in range(n_classes):
        index = np.flatnonzero(y == class_id)
        if len(index) == 0:
            continue
        take = index[mes_indices(features[index], quota)]
        kept_x.append(x[take])
        kept_y.append(np.full(len(take), class_id, dtype=np.int64))
    return np.concatenate(kept_x, axis=0), np.concatenate(kept_y, axis=0), quota
