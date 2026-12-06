"""Two views: scale, jitter, then a shared contiguous time mask. Order is kept."""

from __future__ import annotations

import torch


def augment_view(x: torch.Tensor) -> torch.Tensor:
    batch, _, length = x.shape
    scale = torch.empty(batch, 1, 1, device=x.device, dtype=x.dtype).uniform_(0.8, 1.2)
    noise_std = x.detach().std(dim=-1, keepdim=True).clamp_min(1e-6) * 0.05
    out = x * scale + torch.randn_like(x) * noise_std
    span = max(length // 10, 1)
    start_max = max(length - span, 0)
    start = torch.randint(0, start_max + 1, (batch,), device=x.device)
    time = torch.arange(length, device=x.device)
    mask = (time.unsqueeze(0) >= start.unsqueeze(1)) & (time.unsqueeze(0) < (start + span).unsqueeze(1))
    return out.masked_fill(mask.unsqueeze(1), 0.0)
