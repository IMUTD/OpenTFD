"""One persistent TS2Vec encoder and a cosine head. Later packets do not read labels."""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import copy
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, pairwise_distances, silhouette_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "opentfd"))
sys.path.insert(0, str(ROOT / "cluster_bench"))
sys.path.insert(0, str(ROOT / "cluster_bench" / "third_party" / "TS2Vec"))

from augment import augment_view  # noqa: E402
from losses import class_mean_ce, prototype_loss, supervised_contrastive  # noqa: E402
from memory import mes_indices  # noqa: E402
from metrics import joint_accuracies, leak_in  # noqa: E402
from ts2vec import TS2Vec  # noqa: E402


def seed_everything(seed: int) -> None:
    """Pin Python, NumPy, PyTorch, and CUDA to one seed."""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def to_ntc(x: np.ndarray) -> np.ndarray:
    """Stored windows are (N, C, T). TS2Vec reads (N, T, C)."""
    return np.transpose(np.asarray(x, dtype=np.float32), (0, 2, 1))


def pool_u(hidden: torch.Tensor) -> torch.Tensor:
    return F.max_pool1d(hidden.transpose(1, 2), kernel_size=hidden.size(1)).squeeze(-1)


def peak_curve(x_ntc: np.ndarray) -> np.ndarray:
    """Sum one Gaussian per kept spectral peak, then make each row a unit vector.

    The input is (N, T, C). The curve lives on the frequency bins after the DC
    term is dropped, so its length is T // 2. It is not passed through TS2Vec.
    """
    wave = np.asarray(x_ntc, dtype=np.float64)
    if wave.ndim != 3:
        raise RuntimeError(f"窗口维度是 {wave.ndim}")
    spectrum = np.abs(np.fft.rfft(wave, axis=1)).mean(axis=2)[:, 1:]
    count, bins = spectrum.shape
    curve = np.zeros((count, bins), dtype=np.float64)
    grid = np.arange(bins, dtype=np.float64)
    width_to_sigma = 2.0 * math.sqrt(2.0 * math.log(2.0))
    for index in range(count):
        magnitude = spectrum[index]
        tallest = float(magnitude.max()) if bins else 0.0
        if tallest <= 0.0:
            continue
        floor = 0.2 * tallest
        for bin_index in range(1, bins - 1):
            height = float(magnitude[bin_index])
            if height < magnitude[bin_index - 1] or height < magnitude[bin_index + 1]:
                continue
            if height < floor:
                continue
            half = height / 2.0
            left = bin_index
            while left > 0 and magnitude[left - 1] >= half:
                left -= 1
            right = bin_index
            while right < bins - 1 and magnitude[right + 1] >= half:
                right += 1
            sigma = max(right - left + 1, 1) / width_to_sigma
            curve[index] += height * np.exp(-0.5 * ((grid - bin_index) / sigma) ** 2)
    norm = np.linalg.norm(curve, axis=1, keepdims=True)
    return (curve / np.clip(norm, 1e-6, None)).astype(np.float32)


def _per_class(y_true: np.ndarray, y_pred: np.ndarray, head_map: dict[int, int]) -> dict[str, float]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    scores = {}
    for label in sorted(int(value) for value in np.unique(y_true)):
        mask = y_true == label
        head = head_map.get(label)
        scores[str(label)] = 0.0 if head is None else float((y_pred[mask] == int(head)).mean())
    return scores


def _purity(labels: np.ndarray, truth: np.ndarray) -> float:
    labels = np.asarray(labels)
    truth = np.asarray(truth, dtype=np.int64)
    if len(truth) == 0:
        return float("nan")
    hit = 0
    for cluster in np.unique(labels):
        chosen = truth[labels == cluster]
        if len(chosen):
            hit += int(np.bincount(chosen).max())
    return float(hit / len(truth))


def _cluster_quality(labels: np.ndarray, train_y: np.ndarray, new_classes: list[int]) -> dict:
    labels = np.asarray(labels, dtype=np.int64)
    train_y = np.asarray(train_y, dtype=np.int64)

    def pack(mask: np.ndarray) -> dict:
        count = int(mask.sum())
        if count < 2:
            return {"ari": None, "nmi": None, "purity": None, "n": count}
        lab = labels[mask]
        truth = train_y[mask]
        return {
            "ari": float(adjusted_rand_score(truth, lab)),
            "nmi": float(normalized_mutual_info_score(truth, lab)),
            "purity": _purity(lab, truth),
            "n": count,
        }

    valid = labels >= 0
    new_mask = valid & np.isin(train_y, np.asarray(new_classes, dtype=np.int64))
    return {"all": pack(valid), "new": pack(new_mask)}


def _forgetting(rows: list[dict]) -> dict[str, float]:
    first: dict[str, float] = {}
    last: dict[str, float] = {}
    for row in rows:
        for label, accuracy in (row.get("per_class") or {}).items():
            if label not in first:
                first[label] = float(accuracy)
            last[label] = float(accuracy)
    return {label: float(first[label] - last[label]) for label in first}


def _saved_predictions(
    test_y: np.ndarray,
    test_pred: np.ndarray,
    head_map: dict[int, int],
    arrival_y: np.ndarray,
    arrival_cluster: np.ndarray,
    arrival_pred: np.ndarray,
    new_classes: list[int] | None,
    arrival_gate: np.ndarray | None = None,
) -> dict:
    per_class = _per_class(test_y, test_pred, head_map)
    fields = {
        "per_class": per_class,
        "macro_accuracy": float(np.mean(list(per_class.values()))) if per_class else float("nan"),
        "head_map": {str(int(label)): int(head) for label, head in sorted(head_map.items())},
        "test_y": np.asarray(test_y, dtype=np.int64),
        "test_pred": np.asarray(test_pred, dtype=np.int64),
        "arrival_y": np.asarray(arrival_y, dtype=np.int64),
        "arrival_cluster": np.asarray(arrival_cluster, dtype=np.int64),
        "arrival_pred": np.asarray(arrival_pred, dtype=np.int64),
    }
    if arrival_gate is not None:
        fields["arrival_gate"] = np.asarray(arrival_gate, dtype=np.int64)
    if new_classes is not None and len(fields["arrival_cluster"]):
        fields["cluster_quality"] = _cluster_quality(fields["arrival_cluster"], fields["arrival_y"], new_classes)
    return fields


def _format_per_class(per_class: dict[str, float]) -> str:
    return " ".join(f"{label}:{accuracy:.3f}" for label, accuracy in per_class.items())


def _fmt_score(value) -> str:
    if value is None:
        return "nan"
    number = float(value)
    if not np.isfinite(number):
        return "nan"
    return f"{number:.4f}"


def _cluster_bands(labels: np.ndarray, train_y: np.ndarray) -> list[dict]:
    labels = np.asarray(labels, dtype=np.int64)
    train_y = np.asarray(train_y, dtype=np.int64)
    groups = []
    for cluster in sorted(set(int(value) for value in labels.tolist())):
        chosen = train_y[labels == cluster]
        classes, counts = np.unique(chosen, return_counts=True)
        groups.append({
            "cluster": int(cluster),
            "count": int(len(chosen)),
            "classes": {str(int(class_id)): int(count) for class_id, count in zip(classes, counts)},
        })
    return groups


class CosineHead(nn.Module):
    def __init__(self, dim: int, n_classes: int, scale: float = 10.0):
        super().__init__()
        self.scale = float(scale)
        self.weight = nn.Parameter(torch.randn(n_classes, dim) * 0.02)
        self.register_buffer("open", torch.ones(n_classes))

    def expand(self, count: int) -> None:
        if count <= 0:
            return
        extra = nn.Parameter(torch.randn(count, self.weight.shape[1], device=self.weight.device) * 0.02)
        self.weight = nn.Parameter(torch.cat([self.weight.data, extra.data], dim=0))
        self.open = torch.cat([self.open, torch.ones(count, device=self.open.device)])

    def close(self, heads: list[int]) -> None:
        for head in heads:
            self.open[head] = 0

    def logits(self, u: torch.Tensor, columns: torch.Tensor | None = None) -> torch.Tensor:
        weight = self.weight if columns is None else self.weight[columns]
        opened = self.open if columns is None else self.open[columns]
        z = F.normalize(u, dim=-1)
        w = F.normalize(weight, dim=-1)
        scores = self.scale * (z @ w.T)
        closed = opened <= 0
        if bool(closed.any()):
            scores = scores.masked_fill(closed.unsqueeze(0), -1e9)
        return scores


class Bundle:
    def __init__(
        self, channels: int, n_classes: int, device: torch.device, scale: float = 10.0, depth: int = 10,
        peak_curve: bool = False, curve_dim: int = 0, curve_scale: float = 1.0,
    ):
        self.device = device
        self.peak_curve = bool(peak_curve)
        self.curve_dim = int(curve_dim) if self.peak_curve else 0
        self.curve_scale = float(curve_scale)
        if self.peak_curve and self.curve_dim <= 0:
            raise RuntimeError("锋曲线长度没有设置")
        self.ts = TS2Vec(input_dims=channels, output_dims=320, hidden_dims=64, depth=int(depth), device=device, lr=0.001, batch_size=16)
        self.head = CosineHead(320 + self.curve_dim, n_classes, scale).to(device)

    @property
    def encoder(self) -> nn.Module:
        return self.ts.net.module

    def contrast(self, x_ntc: np.ndarray, steps: int | None = None, seed: int | None = None) -> None:
        if steps is None:
            self.ts.fit(x_ntc, verbose=False, seed=seed)
            return
        self.ts._net.load_state_dict(self.encoder.state_dict())
        self.ts.fit(x_ntc, n_iters=self.ts.n_iters + int(steps), verbose=False, seed=seed)
        self.encoder.load_state_dict(self.ts._net.state_dict())

    def embed(self, x_ntc: torch.Tensor) -> torch.Tensor:
        pooled = pool_u(self.encoder(x_ntc.clone(), "all_true"))
        if not self.peak_curve:
            return pooled
        context = F.normalize(pooled, dim=-1)
        curve = peak_curve(x_ntc.detach().cpu().numpy())
        if int(curve.shape[1]) != self.curve_dim:
            raise RuntimeError(f"锋曲线长度是 {curve.shape[1]}")
        spectral = torch.as_tensor(curve, dtype=context.dtype, device=context.device)
        spectral = spectral * self.curve_scale
        return torch.cat([context, spectral], dim=-1)

    def logits(self, x_ntc: torch.Tensor, columns: torch.Tensor | None = None) -> torch.Tensor:
        return self.head.logits(self.embed(x_ntc), columns)


def _chunks(module_call, x: torch.Tensor, chunk: int) -> torch.Tensor:
    parts = [module_call(x[start : start + chunk]) for start in range(0, len(x), chunk)]
    return torch.cat(parts, dim=0)


@torch.no_grad()
def embed_numpy(bundle: Bundle, x_ntc: np.ndarray, chunk: int = 32) -> torch.Tensor:
    bundle.encoder.eval()
    parts = []
    for start in range(0, len(x_ntc), chunk):
        batch = torch.as_tensor(x_ntc[start : start + chunk], dtype=torch.float32, device=bundle.device)
        parts.append(F.normalize(bundle.embed(batch), dim=-1).cpu())
    return torch.cat(parts, dim=0)


@torch.no_grad()
def predict(bundle: Bundle, x_ntc: np.ndarray, chunk: int = 32) -> np.ndarray:
    bundle.encoder.eval()
    bundle.head.eval()
    chosen = []
    for start in range(0, len(x_ntc), chunk):
        batch = torch.as_tensor(x_ntc[start : start + chunk], dtype=torch.float32, device=bundle.device)
        chosen.append(bundle.logits(batch).argmax(dim=-1).cpu())
    return torch.cat(chosen).numpy().astype(np.int64)


def partition(features: np.ndarray, m_max: int, seed: int, floor: float, rule: str) -> dict:
    n = len(features)
    if n < 5 or m_max < 1:
        return {"k": 0, "silhouette": None, "scores": {}, "labels": np.zeros(n, dtype=np.int64)}
    upper = min(int(m_max), n - 1)
    if upper < 2:
        return {"k": 1, "silhouette": None, "scores": {}, "labels": np.zeros(n, dtype=np.int64)}
    distances = pairwise_distances(np.asarray(features, dtype=np.float64), metric="euclidean")
    scored = []
    for k in range(2, upper + 1):
        labels = KMeans(n_clusters=k, n_init=1, random_state=seed, max_iter=300).fit_predict(features).astype(np.int64)
        try:
            score = float(silhouette_score(distances, labels, metric="precomputed"))
        except ValueError:
            continue
        scored.append((k, score, labels))
    scores = {str(k): score for k, score, _labels in scored}
    if not scored or max(item[1] for item in scored) < floor:
        silhouette = None if not scored else max(item[1] for item in scored)
        return {"k": 1, "silhouette": silhouette, "scores": scores, "labels": np.zeros(n, dtype=np.int64)}
    best = max(item[1] for item in scored)
    if rule == "max":
        chosen = max(scored, key=lambda item: item[1])
    elif rule == "margin":
        chosen = max((item for item in scored if item[1] >= best - 0.05), key=lambda item: item[0])
    elif rule == "min_margin":
        band = [item for item in scored if item[1] >= floor and item[1] >= best - 0.05]
        chosen = min(band, key=lambda item: item[0])
    else:
        raise ValueError(rule)
    return {"k": int(chosen[0]), "silhouette": float(chosen[1]), "scores": scores, "labels": chosen[2].astype(np.int64)}


def partition_fixed(features: np.ndarray, true_k: int, m_max: int, seed: int) -> dict:
    """Cluster with a given class count. The count is not chosen from silhouette."""
    n = len(features)
    asked = int(true_k)
    if n < 5 or m_max < 1:
        return {
            "k": 0, "silhouette": None, "scores": {},
            "labels": np.zeros(n, dtype=np.int64), "oracle_k": asked,
        }
    upper = min(int(m_max), n - 1)
    used = min(max(asked, 1), upper)
    if used < 2:
        return {
            "k": 1, "silhouette": None, "scores": {},
            "labels": np.zeros(n, dtype=np.int64), "oracle_k": asked,
        }
    labels = KMeans(n_clusters=used, n_init=1, random_state=seed, max_iter=300).fit_predict(features).astype(np.int64)
    distances = pairwise_distances(np.asarray(features, dtype=np.float64), metric="euclidean")
    try:
        score = float(silhouette_score(distances, labels, metric="precomputed"))
    except ValueError:
        score = None
    return {
        "k": used,
        "silhouette": score,
        "scores": {} if score is None else {str(used): score},
        "labels": labels,
        "oracle_k": asked,
    }


def select_memory(bundle: Bundle, x_ntc: np.ndarray, y: np.ndarray, total_slots: int, chunk: int, mes_mode: str = "far", seed: int = 0):
    n_classes = max(int(y.max()) + 1, 1) if len(y) else 1
    quota = max(1, math.ceil(total_slots / n_classes))
    features = embed_numpy(bundle, x_ntc, chunk)
    rng = np.random.RandomState(int(seed))
    kept_x, kept_y = [], []
    for class_id in sorted(set(int(v) for v in y.tolist())):
        index = np.flatnonzero(y == class_id)
        take = index[mes_indices(features[index].to(bundle.device), quota, mes_mode, rng)]
        kept_x.append(x_ntc[take])
        kept_y.append(np.full(len(take), class_id, dtype=np.int64))
    return np.concatenate(kept_x), np.concatenate(kept_y), quota


def requota(bundle, memory_x, memory_y, fresh_x, fresh_y, active, total_slots, chunk, mes_mode: str = "far", seed: int = 0, fixed_quota: int | None = None):
    if fixed_quota is None:
        quota = max(1, math.ceil(total_slots / max(len(active), 1)))
    else:
        quota = max(1, int(fixed_quota))
    rng = np.random.RandomState(int(seed))
    kept_x, kept_y = [], []
    for head in active:
        parts = []
        if len(memory_y):
            old = memory_x[np.asarray(memory_y) == head]
            if len(old):
                parts.append(old)
        if len(fresh_y):
            fresh = fresh_x[np.asarray(fresh_y) == head]
            if len(fresh):
                parts.append(fresh)
        if not parts:
            continue
        pool = np.concatenate(parts, axis=0)
        take = mes_indices(embed_numpy(bundle, pool, chunk).to(bundle.device), quota, mes_mode, rng)
        kept_x.append(pool[take])
        kept_y.append(np.full(len(take), int(head), dtype=np.int64))
    if not kept_x:
        return memory_x[:0], memory_y[:0], quota
    return np.concatenate(kept_x), np.concatenate(kept_y), quota


def _occupy(bundle: Bundle, n_old: int, x_ntc: np.ndarray, labels: np.ndarray, features: torch.Tensor, minimum: int, init: str) -> np.ndarray:
    labels = np.asarray(labels, dtype=np.int64)
    counts = {int(c): int(np.sum(labels == c)) for c in set(labels.tolist())}
    chosen = [c for c, count in counts.items() if count >= minimum]
    chosen.sort(key=lambda c: (-counts[c], c))
    width = int(bundle.head.weight.shape[0]) - n_old
    chosen = chosen[:width]
    targets = np.full(len(labels), -1, dtype=np.int64)
    with torch.no_grad():
        for slot, cluster in enumerate(chosen):
            head = n_old + slot
            if init == "mean":
                member = torch.as_tensor(labels == cluster)
                bundle.head.weight[head] = F.normalize(features[member].mean(dim=0), dim=0).to(bundle.device)
            targets[labels == cluster] = head
    bundle.head.close(list(range(n_old + len(chosen), n_old + width)))
    return targets


def _curve_tau(curves: np.ndarray, train_y: np.ndarray, classes: list[int]) -> float:
    scores = []
    train_y = np.asarray(train_y, dtype=np.int64)
    for class_id in classes:
        chosen = curves[train_y == class_id]
        if len(chosen) == 0:
            continue
        center = chosen.mean(axis=0)
        center = center / max(float(np.linalg.norm(center)), 1e-6)
        scores.append(float((chosen @ center).mean()))
    if not scores:
        raise RuntimeError("会话 0 没有可用于紧密程度的类")
    return float(min(scores))


def _drop_loose(curves: np.ndarray, labels: np.ndarray, tau: float, minimum: int) -> tuple[np.ndarray, int]:
    labels = np.asarray(labels, dtype=np.int64).copy()
    dropped = 0
    for cluster in sorted(set(int(value) for value in labels.tolist())):
        member = np.flatnonzero(labels == cluster)
        if len(member) < minimum:
            continue
        chosen = curves[member]
        center = chosen.mean(axis=0)
        center = center / max(float(np.linalg.norm(center)), 1e-6)
        if float((chosen @ center).mean()) < tau:
            labels[member] = -(member + 1)
            dropped += 1
    return labels, dropped


def _occupy_center(bundle: Bundle, n_old: int, x_ntc: np.ndarray, labels: np.ndarray, minimum: int, chunk: int, limit: int) -> tuple[np.ndarray, list[int]]:
    labels = np.asarray(labels, dtype=np.int64)
    counts = {int(c): int(np.sum(labels == c)) for c in set(labels.tolist())}
    chosen = [c for c, count in counts.items() if count >= minimum and c >= 0]
    chosen.sort(key=lambda c: (-counts[c], c))
    chosen = chosen[:int(limit)]
    pred = predict(bundle, x_ntc, chunk)
    targets = np.full(len(labels), -1, dtype=np.int64)
    opened: list[int] = []
    with torch.no_grad():
        for cluster in chosen:
            member = labels == cluster
            votes = pred[member]
            values, vote_counts = np.unique(votes, return_counts=True)
            best = int(np.argmax(vote_counts))
            if int(vote_counts[best]) * 2 > int(member.sum()):
                targets[member] = int(values[best])
                continue
            opened.append(int(cluster))
        if opened:
            bundle.head.expand(len(opened))
            embedded = embed_numpy(bundle, x_ntc, chunk)
            for slot, cluster in enumerate(opened):
                head = n_old + slot
                member = torch.as_tensor(labels == cluster)
                center = F.normalize(embedded[member].mean(dim=0), dim=0)
                bundle.head.weight[head] = center.to(bundle.device)
                targets[labels == cluster] = head
    return targets, [n_old + slot for slot in range(len(opened))]


def _confirm(bundle, x_ntc, targets, minimum, chunk, closable=None):
    pred = predict(bundle, x_ntc, chunk)
    targets = np.asarray(targets, dtype=np.int64)
    kept, fresh_x, fresh_y, failed = [], [], [], []
    positive = sorted(set(int(v) for v in targets.tolist() if int(v) >= 0))
    if closable is None:
        examine = positive
    else:
        allowed = {int(v) for v in closable}
        examine = [head for head in positive if head in allowed]
    for head in examine:
        agreed = (targets == head) & (pred == head)
        count = int(agreed.sum())
        if count >= minimum:
            kept.append(head)
            fresh_x.append(x_ntc[agreed])
            fresh_y.append(np.full(count, head, dtype=np.int64))
        else:
            failed.append(head)
    bundle.head.close(failed)
    empty_x = np.zeros((0, *x_ntc.shape[1:]), dtype=np.float32)
    if fresh_x:
        return np.asarray(kept, dtype=np.int64), np.concatenate(fresh_x), np.concatenate(fresh_y)
    return np.asarray(kept, dtype=np.int64), empty_x, np.zeros(0, dtype=np.int64)


def _keep_assigned(x_ntc, targets):
    """Keep every pseudo-labeled window and leave heads open."""
    targets = np.asarray(targets, dtype=np.int64)
    positive = sorted(set(int(v) for v in targets.tolist() if int(v) >= 0))
    kept, fresh_x, fresh_y = [], [], []
    for head in positive:
        chosen = targets == head
        count = int(chosen.sum())
        kept.append(head)
        fresh_x.append(x_ntc[chosen])
        fresh_y.append(np.full(count, head, dtype=np.int64))
    empty_x = np.zeros((0, *x_ntc.shape[1:]), dtype=np.float32)
    if fresh_x:
        return np.asarray(kept, dtype=np.int64), np.concatenate(fresh_x), np.concatenate(fresh_y)
    return np.asarray(kept, dtype=np.int64), empty_x, np.zeros(0, dtype=np.int64)


def _prototypes(teacher: nn.Module, bundle: Bundle, memory_x, memory_y, n_heads: int, chunk: int) -> torch.Tensor:
    holder = Bundle.__new__(Bundle)
    holder.device = bundle.device
    holder.ts = bundle.ts
    holder.head = bundle.head
    was = bundle.encoder
    bundle_encoder = teacher

    def embed_teacher(x_ntc):
        return pool_u(teacher(x_ntc, "all_true"))

    teacher.eval()
    parts = []
    with torch.no_grad():
        for start in range(0, len(memory_x), chunk):
            batch = torch.as_tensor(memory_x[start : start + chunk], dtype=torch.float32, device=bundle.device)
            parts.append(F.normalize(embed_teacher(batch), dim=-1))
    features = torch.cat(parts, dim=0)
    labels = torch.as_tensor(memory_y, device=features.device)
    rows = []
    for head in range(n_heads):
        chosen = features[labels == head]
        if chosen.numel() == 0:
            rows.append(torch.zeros(features.shape[1], device=features.device))
        else:
            rows.append(F.normalize(chosen.mean(dim=0), dim=0))
    del holder, was, bundle_encoder
    return torch.stack(rows, dim=0)


def _backward_class_mean(bundle, memory, labels, columns, chunk, sample_ce: bool = False) -> torch.Tensor:
    host = labels.detach().cpu().numpy()
    counts = {int(c): int(np.sum(host == c)) for c in np.unique(host)}
    n_classes = max(len(counts), 1)
    total_windows = max(len(memory), 1)
    total = 0.0
    for start in range(0, len(memory), chunk):
        y = labels[start : start + chunk]
        logits = bundle.logits(memory[start : start + chunk], columns)
        if sample_ce:
            loss = F.cross_entropy(logits, y, reduction="sum") / total_windows
        else:
            loss = logits.sum() * 0.0
            for class_id in y.unique().tolist():
                mask = y == class_id
                part = F.cross_entropy(logits[mask], y[mask], reduction="sum")
                loss = loss + part / counts[int(class_id)] / n_classes
        loss.backward()
        total += float(loss.detach())
    return torch.tensor(total)


def _backward_proto(bundle, memory, memory_y, prototypes, chunk, coef) -> torch.Tensor:
    labels = np.asarray(memory_y)
    counts = {int(c): int(np.sum(labels == c)) for c in np.unique(labels)}
    n_classes = max(len(counts), 1)
    total = 0.0
    for _view in range(2):
        for start in range(0, len(memory), chunk):
            raw = memory[start : start + chunk]
            viewed = augment_view(raw.transpose(1, 2)).transpose(1, 2)
            embedded = F.normalize(bundle.embed(viewed), dim=-1)
            y = labels[start : start + chunk]
            loss = embedded.sum() * 0.0
            for class_id, count in counts.items():
                mask = torch.as_tensor(y == class_id, device=embedded.device)
                if not bool(mask.any()):
                    continue
                cosine = (embedded[mask] * prototypes[class_id]).sum(dim=-1)
                loss = loss + (1.0 - cosine).sum() / count / n_classes / 2.0
            (coef * loss).backward()
            total += float(loss.detach())
    return torch.tensor(total)


def probe_features(arrival_ntc: np.ndarray, device, seed: int, depth: int = 10, peak_curve_on: bool = False) -> np.ndarray:
    """A disposable TS2Vec. Only its pooled vectors are kept."""
    seed = int(seed)
    seed_everything(seed)
    probe = TS2Vec(
        input_dims=int(arrival_ntc.shape[-1]), output_dims=320, hidden_dims=64, depth=int(depth),
        device=device, lr=0.001, batch_size=16,
    )
    probe.fit(np.asarray(arrival_ntc, dtype=np.float32), verbose=False, seed=seed)
    raw = probe.encode(np.asarray(arrival_ntc, dtype=np.float32), encoding_window="full_series")
    if torch.is_tensor(raw):
        raw = raw.detach().cpu().numpy()
    raw = np.asarray(raw, dtype=np.float32)
    norm = np.linalg.norm(raw, axis=1, keepdims=True)
    del probe
    if device.type == "cuda":
        torch.cuda.empty_cache()
    context = raw / np.clip(norm, 1e-6, None)
    if not peak_curve_on:
        return context
    spectral = peak_curve(arrival_ntc)
    joined = np.concatenate([context, spectral], axis=1)
    joined_norm = np.linalg.norm(joined, axis=1, keepdims=True)
    return joined / np.clip(joined_norm, 1e-6, None)


def _mean_ari(features: np.ndarray, k: int, seed: int, repeats: int = 5) -> float:
    n = len(features)
    take = max(int(round(0.8 * n)), k + 1)
    take = min(take, n)
    rng = np.random.RandomState(seed)
    labelings = []
    for repeat in range(repeats):
        chosen = rng.choice(n, size=take, replace=False)
        model = KMeans(n_clusters=k, n_init=1, random_state=seed + repeat, max_iter=300)
        model.fit(features[chosen])
        labelings.append(model.predict(features))
    values = [
        adjusted_rand_score(labelings[left], labelings[right])
        for left in range(repeats)
        for right in range(left + 1, repeats)
    ]
    return float(np.mean(values)) if values else 0.0


def partition_stable(features: np.ndarray, m_max: int, seed: int, floor: float) -> dict:
    n = len(features)
    upper = min(int(m_max), n - 1)
    if n < 5 or m_max < 1 or upper < 2:
        return partition(features, m_max, seed, floor, "max")
    distances = pairwise_distances(np.asarray(features, dtype=np.float64), metric="euclidean")
    scored = []
    for k in range(2, upper + 1):
        labels = KMeans(n_clusters=k, n_init=1, random_state=seed, max_iter=300).fit_predict(features).astype(np.int64)
        try:
            score = float(silhouette_score(distances, labels, metric="precomputed"))
        except ValueError:
            continue
        scored.append((k, score, labels, _mean_ari(features, k, seed + 17 * k)))
    scores = {str(k): score for k, score, _labels, _ari in scored}
    if not scored:
        return {"k": 1, "silhouette": None, "scores": {}, "labels": np.zeros(n, dtype=np.int64)}
    by_silhouette = max(scored, key=lambda item: item[1])
    by_ari = max(scored, key=lambda item: (item[3], item[1]))
    chosen = by_silhouette if by_ari[3] < by_silhouette[3] else by_ari
    if chosen[1] < floor:
        return {"k": 1, "silhouette": float(chosen[1]), "scores": scores, "labels": np.zeros(n, dtype=np.int64)}
    return {
        "k": int(chosen[0]),
        "silhouette": float(chosen[1]),
        "scores": scores,
        "labels": chosen[2].astype(np.int64),
    }


def bisect_labels(features: np.ndarray, found: dict, m_max: int, minimum: int, floor: float, seed: int) -> dict:
    labels = np.asarray(found["labels"], dtype=np.int64).copy()
    if len(labels) == 0:
        return found
    split = False

    def occupied_ids():
        counts = {int(c): int(np.sum(labels == c)) for c in set(labels.tolist())}
        return [c for c, count in counts.items() if count >= minimum]

    while len(occupied_ids()) < int(m_max):
        cuts = []
        for cluster in occupied_ids():
            index = np.flatnonzero(labels == cluster)
            if len(index) < 10:
                continue
            sub = features[index]
            parts = KMeans(n_clusters=2, n_init=1, random_state=seed + int(cluster) + 101, max_iter=300).fit_predict(sub)
            if int(np.sum(parts == 0)) < minimum or int(np.sum(parts == 1)) < minimum:
                continue
            try:
                score = float(silhouette_score(sub, parts))
            except ValueError:
                continue
            if score < floor:
                continue
            cuts.append((score, cluster, index, parts))
        if not cuts:
            break
        _score, _cluster, index, parts = max(cuts, key=lambda item: item[0])
        labels[index[parts == 1]] = int(labels.max()) + 1
        split = True
    result = dict(found)
    result["labels"] = labels
    if split:
        result["k"] = len(occupied_ids())
    return result


def _project_new_heads(head: CosineHead, n_old: int) -> None:
    with torch.no_grad():
        old_index = [i for i in range(int(n_old)) if float(head.open[i]) > 0]
        if not old_index or int(head.weight.shape[0]) <= int(n_old):
            return
        basis = []
        for row in head.weight[old_index]:
            direction = row.detach().clone()
            for previous in basis:
                direction = direction - previous * torch.dot(previous, direction)
            length = torch.linalg.vector_norm(direction)
            if float(length) > 1e-6:
                basis.append(direction / length)
        if not basis:
            return
        frame = torch.stack(basis, dim=0)
        for index in range(int(n_old), int(head.weight.shape[0])):
            if float(head.open[index]) <= 0:
                continue
            direction = head.weight[index]
            direction = direction - frame.T @ (frame @ direction)
            length = torch.linalg.vector_norm(direction)
            if float(length) < 1e-6:
                direction = torch.randn_like(direction)
                direction = direction - frame.T @ (frame @ direction)
                length = torch.linalg.vector_norm(direction).clamp_min(1e-6)
            head.weight[index] = direction / length


def _augment_ntc(x_ntc: torch.Tensor) -> torch.Tensor:
    return augment_view(x_ntc.transpose(1, 2)).transpose(1, 2)


def _align_epoch(bundle, arrival, targets, memory_x, memory_y, batch_size, seed, orthogonal, n_old):
    assigned = np.flatnonzero(np.asarray(targets) >= 0)
    if len(assigned) < 2 or len(memory_x) == 0:
        return
    optimizer = torch.optim.AdamW(bundle.encoder.parameters(), lr=1e-3, weight_decay=0.0)
    memory = torch.as_tensor(memory_x, dtype=torch.float32, device=bundle.device)
    memory_label = np.asarray(memory_y, dtype=np.int64)
    rng = np.random.RandomState(seed)
    bundle.encoder.train()
    order = rng.permutation(assigned)
    for start in range(0, len(order), batch_size):
        chosen = order[start : start + batch_size]
        goal = np.asarray(targets, dtype=np.int64)[chosen]
        view_a = _augment_ntc(arrival[torch.as_tensor(chosen, device=bundle.device)])
        view_b = _augment_ntc(arrival[torch.as_tensor(chosen, device=bundle.device)])
        take = min(batch_size, len(memory))
        remembered = rng.choice(len(memory), size=take, replace=False)
        memory_a = _augment_ntc(memory[torch.as_tensor(remembered, device=bundle.device)])
        memory_b = _augment_ntc(memory[torch.as_tensor(remembered, device=bundle.device)])
        embedded_a = torch.cat([bundle.embed(view_a), bundle.embed(memory_a)], dim=0)
        embedded_b = torch.cat([bundle.embed(view_b), bundle.embed(memory_b)], dim=0)
        labels = np.concatenate([goal, memory_label[remembered]])
        loss = supervised_contrastive(
            embedded_a,
            embedded_b,
            torch.as_tensor(labels, dtype=torch.long, device=bundle.device),
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if orthogonal:
            _project_new_heads(bundle.head, n_old)
    print("align contrast one epoch", flush=True)


def _train(bundle, memory_x, memory_y, arrival_x, targets, epochs, batch_size, seed, chunk, proto_coef, prototypes, old_only, joint_step=False, orthogonal=False, n_old=0, orthogonal_each_step=True, sample_ce=False, replay=True):
    seed_everything(int(seed))
    params = list(bundle.encoder.parameters()) + list(bundle.head.parameters())
    optimizer = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    memory = torch.as_tensor(memory_x, dtype=torch.float32, device=bundle.device)
    memory_label = torch.as_tensor(memory_y, dtype=torch.long, device=bundle.device)
    old_columns = None
    if old_only:
        old_columns = torch.as_tensor(sorted(set(int(v) for v in memory_y.tolist())), dtype=torch.long, device=bundle.device)
        remap = {int(v): i for i, v in enumerate(old_columns.tolist())}
        memory_label = torch.as_tensor([remap[int(v)] for v in memory_y.tolist()], dtype=torch.long, device=bundle.device)
    rng = np.random.RandomState(seed)
    n_arrival = 0 if arrival_x is None else len(arrival_x)
    arrival = None if n_arrival == 0 else torch.as_tensor(arrival_x, dtype=torch.float32, device=bundle.device)
    head_target = None if targets is None else np.asarray(targets, dtype=np.int64)
    last = {}
    if orthogonal:
        _project_new_heads(bundle.head, n_old)
    for epoch in range(epochs):
        bundle.encoder.train()
        bundle.head.train()
        if joint_step and arrival is not None:
            order = rng.permutation(n_arrival)
            loss_ce_sum = 0.0
            loss_proto_sum = 0.0
            loss_new = 0.0
            steps = 0
            for start in range(0, n_arrival, batch_size):
                chosen = order[start : start + batch_size]
                optimizer.zero_grad()
                updated = False
                if replay:
                    loss_ce = _backward_class_mean(bundle, memory, memory_label, old_columns, chunk, sample_ce)
                    loss_proto = loss_ce.new_zeros(())
                    if proto_coef > 0 and prototypes is not None:
                        loss_proto = _backward_proto(bundle, memory, memory_y, prototypes, chunk, proto_coef)
                    updated = True
                else:
                    loss_ce = bundle.head.weight.new_zeros(())
                    loss_proto = bundle.head.weight.new_zeros(())
                keep = head_target[chosen] >= 0
                if np.any(keep):
                    goal = torch.as_tensor(head_target[chosen[keep]], dtype=torch.long, device=bundle.device)
                    batch = arrival[torch.as_tensor(chosen[keep], device=bundle.device)]
                    loss_new_t = _backward_class_mean(bundle, batch, goal, None, chunk, sample_ce)
                    loss_new += float(loss_new_t.detach())
                    updated = True
                if updated:
                    optimizer.step()
                    if orthogonal and orthogonal_each_step:
                        _project_new_heads(bundle.head, n_old)
                loss_ce_sum += float(loss_ce.detach())
                loss_proto_sum += float(loss_proto.detach())
                steps += 1
            last = {
                "epoch": epoch,
                "ce": loss_ce_sum / max(steps, 1),
                "proto": loss_proto_sum / max(steps, 1),
                "new": loss_new,
            }
        else:
            if replay:
                optimizer.zero_grad()
                loss_ce = _backward_class_mean(bundle, memory, memory_label, old_columns, chunk, sample_ce)
                loss_proto = loss_ce.new_zeros(())
                if proto_coef > 0 and prototypes is not None:
                    loss_proto = _backward_proto(bundle, memory, memory_y, prototypes, chunk, proto_coef)
                optimizer.step()
                if orthogonal and orthogonal_each_step:
                    _project_new_heads(bundle.head, n_old)
            else:
                loss_ce = bundle.head.weight.new_zeros(())
                loss_proto = bundle.head.weight.new_zeros(())
            loss_new = 0.0
            if arrival is not None:
                order = rng.permutation(n_arrival)
                for start in range(0, n_arrival, batch_size):
                    chosen = order[start : start + batch_size]
                    keep = head_target[chosen] >= 0
                    if not np.any(keep):
                        continue
                    optimizer.zero_grad()
                    goal = torch.as_tensor(head_target[chosen[keep]], dtype=torch.long, device=bundle.device)
                    batch = arrival[torch.as_tensor(chosen[keep], device=bundle.device)]
                    loss_new_t = _backward_class_mean(bundle, batch, goal, None, chunk, sample_ce)
                    optimizer.step()
                    if orthogonal and orthogonal_each_step:
                        _project_new_heads(bundle.head, n_old)
                    loss_new += float(loss_new_t.detach())
            last = {"epoch": epoch, "ce": float(loss_ce.detach()), "proto": float(loss_proto.detach()), "new": loss_new}
        print(f"epoch {epoch:03d} ce {last['ce']:.4f} proto {last['proto']:.4f} new {last['new']:.4f}", flush=True)
    return last


KNN_K = 5


def _clip_cosine(values: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(values, dtype=np.float64), -1.0, 1.0)


def _head_matrix(bundle: Bundle) -> tuple[np.ndarray, np.ndarray]:
    weight = bundle.head.weight.detach().float().cpu().numpy().astype(np.float64)
    opened = bundle.head.open.detach().cpu().numpy()
    ids, rows = [], []
    for index in range(len(weight)):
        if float(opened[index]) <= 0:
            continue
        norm = float(np.linalg.norm(weight[index]))
        if norm <= 0.0:
            continue
        ids.append(index)
        rows.append(weight[index] / norm)
    if not rows:
        return np.zeros(0, dtype=np.int64), np.zeros((0, weight.shape[1]), dtype=np.float64)
    return np.asarray(ids, dtype=np.int64), np.stack(rows, axis=0)


def _filter_memory(memory_z: np.ndarray, memory_y: np.ndarray, head_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    memory_y = np.asarray(memory_y, dtype=np.int64)
    if len(memory_y) == 0:
        return memory_z[:0], memory_y
    allowed = {int(value) for value in np.asarray(head_ids).tolist()}
    keep = np.asarray([int(value) in allowed for value in memory_y.tolist()], dtype=bool)
    return np.asarray(memory_z, dtype=np.float64)[keep], memory_y[keep]


def _argmax_heads(arrival_z: np.ndarray, head_ids: np.ndarray, head_w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(head_ids, kind="mergesort")
    head_ids = head_ids[order]
    head_w = head_w[order]
    dots = _clip_cosine(np.asarray(arrival_z, dtype=np.float64) @ head_w.T)
    slot = np.argmax(dots, axis=1)
    scores = dots[np.arange(len(arrival_z)), slot]
    return scores, head_ids[slot]


def _open_ids(bundle: Bundle, start: int = 0, end: int | None = None) -> list[int]:
    opened = bundle.head.open.detach().cpu().numpy()
    stop = len(opened) if end is None else end
    return [index for index in range(start, stop) if float(opened[index]) > 0]


def gate_cosine(arrival_z: np.ndarray, memory_z: np.ndarray, memory_y: np.ndarray, head_ids: np.ndarray, head_w: np.ndarray) -> tuple[np.ndarray, dict]:
    targets = np.full(len(arrival_z), -1, dtype=np.int64)
    info = {"tau": None, "known_fraction": 0.0}
    if len(arrival_z) == 0 or len(head_ids) == 0 or len(memory_z) == 0:
        return targets, info
    mus = []
    memory_z = np.asarray(memory_z, dtype=np.float64)
    memory_y = np.asarray(memory_y, dtype=np.int64)
    for head, row in zip(head_ids.tolist(), head_w):
        member = memory_z[memory_y == int(head)]
        if len(member) == 0:
            continue
        mus.append(float(_clip_cosine(member @ row).mean()))
    if not mus:
        return targets, info
    tau = float(min(mus))
    scores, chosen = _argmax_heads(arrival_z, head_ids, head_w)
    known = scores >= tau
    targets[known] = chosen[known]
    info["tau"] = tau
    info["known_fraction"] = float(known.mean())
    return targets, info


def gate_center(arrival_z: np.ndarray, memory_z: np.ndarray, memory_y: np.ndarray) -> tuple[np.ndarray, dict]:
    targets = np.full(len(arrival_z), -1, dtype=np.int64)
    info = {"radii": {}, "max_radius": None, "n_overlap": 0, "known_fraction": 0.0}
    if len(arrival_z) == 0 or len(memory_z) == 0:
        return targets, info
    memory_z = np.asarray(memory_z, dtype=np.float64)
    memory_y = np.asarray(memory_y, dtype=np.int64)
    heads, centers, radii = [], [], []
    for head in sorted(set(int(value) for value in memory_y.tolist())):
        member = memory_z[memory_y == head]
        center = member.mean(axis=0)
        norm = float(np.linalg.norm(center))
        if norm <= 0.0:
            continue
        center = center / norm
        distance = 1.0 - _clip_cosine(member @ center)
        heads.append(head)
        centers.append(center)
        radii.append(float(distance.max()) if len(member) else 0.0)
    if not heads:
        return targets, info
    center_m = np.stack(centers, axis=0)
    distance = 1.0 - _clip_cosine(np.asarray(arrival_z, dtype=np.float64) @ center_m.T)
    radius = np.asarray(radii, dtype=np.float64)
    overlap = 0
    for index in range(len(arrival_z)):
        inside = [slot for slot, value in enumerate(distance[index]) if float(value) <= float(radius[slot])]
        if len(inside) >= 2:
            overlap += 1
        if not inside:
            continue
        slot = min(inside, key=lambda item: (float(distance[index, item]), heads[item]))
        targets[index] = int(heads[slot])
    info["radii"] = {str(head): float(value) for head, value in zip(heads, radii)}
    info["max_radius"] = float(max(radii))
    info["n_overlap"] = int(overlap)
    info["known_fraction"] = float(np.mean(targets >= 0))
    return targets, info


def _neighbor_order(similarity: np.ndarray, banned: int | None = None) -> np.ndarray:
    order = np.lexsort((np.arange(len(similarity)), -np.asarray(similarity, dtype=np.float64)))
    if banned is None:
        return order
    return order[order != int(banned)]


def gate_knn(arrival_z: np.ndarray, memory_z: np.ndarray, memory_y: np.ndarray, head_ids: np.ndarray, head_w: np.ndarray) -> tuple[np.ndarray, dict]:
    targets = np.full(len(arrival_z), -1, dtype=np.int64)
    info = {
        "n_agree_pass": 0,
        "n_knn_only": 0,
        "n_head_only": 0,
        "n_agree_reject": 0,
        "known_fraction": 0.0,
    }
    memory_z = np.asarray(memory_z, dtype=np.float64)
    memory_y = np.asarray(memory_y, dtype=np.int64)
    n_memory = len(memory_z)
    if len(arrival_z) == 0 or n_memory < 2 or len(head_ids) == 0:
        return targets, info
    rank = min(KNN_K, n_memory - 1)
    vote_k = min(KNN_K, n_memory)
    memory_sim = _clip_cosine(memory_z @ memory_z.T)
    rho = {}
    for head in sorted(set(int(value) for value in memory_y.tolist())):
        member = np.flatnonzero(memory_y == head)
        if len(member) == 0:
            continue
        distances = []
        for index in member.tolist():
            order = _neighbor_order(memory_sim[index], index)
            distances.append(1.0 - float(memory_sim[index, order[rank - 1]]))
        rho[head] = float(max(distances))
    scores, classifier = _argmax_heads(arrival_z, head_ids, head_w)
    del scores
    arrival_sim = _clip_cosine(np.asarray(arrival_z, dtype=np.float64) @ memory_z.T)
    for index in range(len(arrival_z)):
        order = _neighbor_order(arrival_sim[index])
        votes = memory_y[order[:vote_k]]
        values, counts = np.unique(votes, return_counts=True)
        best = int(np.argmax(counts))
        majority = int(values[best]) if int(counts[best]) * 2 > vote_k else None
        head = int(classifier[index])
        distance = 1.0 - float(arrival_sim[index, order[rank - 1]])
        if majority is None:
            info["n_head_only"] += 1
            continue
        if majority != head:
            info["n_knn_only"] += 1
            continue
        if distance > float(rho[majority]):
            info["n_agree_reject"] += 1
            continue
        targets[index] = majority
        info["n_agree_pass"] += 1
    info["known_fraction"] = float(np.mean(targets >= 0))
    return targets, info


def _squared_distance(points: np.ndarray, centers: np.ndarray) -> np.ndarray:
    dots = _clip_cosine(np.asarray(points, dtype=np.float64) @ np.asarray(centers, dtype=np.float64).T)
    return np.maximum(2.0 - 2.0 * dots, 0.0)


def _assign_centers(points: np.ndarray, centers: np.ndarray) -> np.ndarray:
    return np.argmin(_squared_distance(points, centers), axis=1).astype(np.int64)


def _normalize_mean(vectors: np.ndarray) -> np.ndarray | None:
    center = np.asarray(vectors, dtype=np.float64).mean(axis=0)
    norm = float(np.linalg.norm(center))
    if norm <= 0.0:
        return None
    return center / norm


def _extra_centers(arrival_z: np.ndarray, anchors: np.ndarray, count: int, rng: np.random.RandomState) -> np.ndarray | None:
    if count <= 0:
        return np.zeros((0, arrival_z.shape[1]), dtype=np.float64)
    if count > len(arrival_z):
        return None
    chosen = []
    used: set[int] = set()
    centers = [row for row in anchors]
    for _ in range(count):
        remain = [index for index in range(len(arrival_z)) if index not in used]
        if not remain:
            return None
        stacked = np.stack(centers, axis=0)
        nearest = _squared_distance(arrival_z, stacked).min(axis=1)
        nearest[list(used)] = 0.0
        total = float(nearest.sum())
        if total <= 0.0:
            pick = int(rng.choice(remain))
        else:
            probs = nearest / total
            pick = int(rng.choice(len(arrival_z), p=probs))
            guard = 0
            while pick in used and guard < len(arrival_z):
                pick = int(rng.choice(len(arrival_z), p=probs))
                guard += 1
            if pick in used:
                pick = int(rng.choice(remain))
        used.add(pick)
        chosen.append(arrival_z[pick])
        centers.append(arrival_z[pick])
    return np.stack(chosen, axis=0)


def _seeded_once(arrival_z, memory_z, memory_y, anchor_heads, anchors, extra, rng):
    centers = np.concatenate([anchors, extra], axis=0) if len(extra) else np.asarray(anchors, dtype=np.float64).copy()
    n_anchor = len(anchor_heads)
    reinited = [False] * len(extra)
    labels = None
    for _step in range(300):
        assigned = _assign_centers(arrival_z, centers)
        empty = [slot for slot in range(len(extra)) if not np.any(assigned == n_anchor + slot)]
        if empty:
            if any(reinited[slot] for slot in empty):
                return None
            for slot in empty:
                centers[n_anchor + slot] = arrival_z[int(rng.randint(0, len(arrival_z)))]
                reinited[slot] = True
            continue
        if labels is not None and np.array_equal(assigned, labels):
            return assigned, centers
        labels = assigned
        updated = centers.copy()
        for slot, head in enumerate(anchor_heads):
            member = memory_z[memory_y == head]
            arrived = arrival_z[assigned == slot]
            parts = [member] if len(arrived) == 0 else [member, arrived]
            center = _normalize_mean(np.concatenate(parts, axis=0))
            if center is None:
                return None
            updated[slot] = center
        for slot in range(len(extra)):
            arrived = arrival_z[assigned == n_anchor + slot]
            center = _normalize_mean(arrived)
            if center is None:
                return None
            updated[n_anchor + slot] = center
        centers = updated
    if labels is None:
        return None
    return labels, centers


def gate_seeded(arrival_z, memory_z, memory_y, m_max: int, floor: float, seed: int) -> dict:
    info = {"anchor_used": False, "anchor_fallback": True, "anchor_m": None, "anchor_silhouette": None, "n_anchor_assigned": 0}
    arrival_z = np.asarray(arrival_z, dtype=np.float64)
    memory_z = np.asarray(memory_z, dtype=np.float64)
    memory_y = np.asarray(memory_y, dtype=np.int64)
    anchor_heads, anchors = [], []
    if len(memory_z):
        for head in sorted(set(int(value) for value in memory_y.tolist())):
            center = _normalize_mean(memory_z[memory_y == head])
            if center is None:
                continue
            anchor_heads.append(head)
            anchors.append(center)
    if not anchor_heads or len(arrival_z) == 0:
        return info
    anchor_m = np.stack(anchors, axis=0)
    scored = []
    upper = min(int(m_max), len(arrival_z))
    for extra_count in range(0, upper + 1):
        rng = np.random.RandomState(int(seed))
        extra = _extra_centers(arrival_z, anchor_m, extra_count, rng)
        if extra is None:
            continue
        fitted = _seeded_once(arrival_z, memory_z, memory_y, anchor_heads, anchor_m, extra, rng)
        if fitted is None:
            continue
        labels, _centers = fitted
        if len(set(int(value) for value in labels.tolist())) < 2:
            continue
        try:
            score = float(silhouette_score(arrival_z, labels, metric="euclidean"))
        except ValueError:
            continue
        scored.append((extra_count, score, labels))
    if not scored:
        return info
    extra_count, score, labels = min(scored, key=lambda item: (-item[1], item[0]))
    info["anchor_m"] = int(extra_count)
    info["anchor_silhouette"] = float(score)
    if score < float(floor):
        return info
    info["anchor_used"] = True
    info["anchor_fallback"] = False
    info["labels"] = labels
    info["anchor_heads"] = anchor_heads
    info["n_anchor_assigned"] = int(np.sum(labels < len(anchor_heads)))
    return info


def _flow_counts(train_y: np.ndarray, targets: np.ndarray, seen: list[int], new_classes: list[int], n_old: int, legal: list[int]) -> dict:
    train_y = np.asarray(train_y, dtype=np.int64)
    targets = np.asarray(targets, dtype=np.int64)
    if len(train_y) != len(targets):
        raise RuntimeError("到达标签和目标长度不同")
    legal_set = {int(value) for value in legal}
    illegal = sorted({int(value) for value in targets.tolist() if int(value) not in legal_set})
    if illegal:
        raise RuntimeError(f"目标编号不合法 {illegal[:8]}")
    is_old = np.isin(train_y, np.asarray(seen, dtype=np.int64))
    is_new = np.isin(train_y, np.asarray(new_classes, dtype=np.int64))
    if int(is_old.sum() + is_new.sum()) != len(train_y) or bool(np.any(is_old & is_new)):
        raise RuntimeError("到达窗口没有分成旧类和新类")

    def parts(mask: np.ndarray) -> tuple[int, int, int]:
        chosen = targets[mask]
        recycled = int(np.sum((chosen >= 0) & (chosen < n_old)))
        to_new = int(np.sum(chosen >= n_old))
        unlabeled = int(np.sum(chosen < 0))
        if recycled + to_new + unlabeled != int(mask.sum()):
            raise RuntimeError("三项之和不等于窗口数")
        return recycled, to_new, unlabeled

    old_recycled, old_to_new, old_unlabeled = parts(is_old)
    new_swallowed, new_to_new, new_unlabeled = parts(is_new)
    dominated = 0
    for head in sorted(value for value in legal_set if value >= n_old):
        member = targets == head
        count = int(member.sum())
        if count and int(np.sum(is_old[member])) * 2 > count:
            dominated += 1
    known = int(np.sum((targets >= 0) & (targets < n_old)))
    return {
        "n_old_recycled": old_recycled,
        "n_old_to_new": old_to_new,
        "n_old_unlabeled": old_unlabeled,
        "n_new_swallowed": new_swallowed,
        "n_new_to_new": new_to_new,
        "n_new_unlabeled": new_unlabeled,
        "n_old_dominated": dominated,
        "n_known": known,
        "n_unknown": int(len(targets) - known),
        "known_fraction": float(known / len(targets)) if len(targets) else 0.0,
    }


def _register_unknown(bundle: Bundle, features: np.ndarray, labels: np.ndarray, n_old: int, minimum: int, m_max: int, head_init: str) -> tuple[np.ndarray, list[int]]:
    if int(bundle.head.weight.shape[0]) != int(n_old):
        raise RuntimeError("登记未知窗口时头的数量已经变过")
    bundle.head.expand(int(m_max))
    targets = _occupy(
        bundle, n_old, np.zeros((len(labels), 1, 1), dtype=np.float32), np.asarray(labels, dtype=np.int64),
        torch.as_tensor(features, dtype=torch.float32), minimum, head_init,
    )
    return targets, _open_ids(bundle, n_old)


def _cluster_features(features: np.ndarray, cfg: dict, session_index: int) -> dict:
    if bool(cfg.get("stable_k")):
        return partition_stable(features, int(cfg["m_max"]), int(cfg["seed"]) + session_index, float(cfg["sil_floor"]))
    return partition(features, int(cfg["m_max"]), int(cfg["seed"]) + session_index, float(cfg["sil_floor"]), cfg["k_rule"])


def run_lifelong(cfg: dict, s0_state: dict | None = None) -> tuple[dict, dict]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sessions = cfg["sessions"]
    first = sessions[0]
    x0 = to_ntc(first["train_x"])
    channels = x0.shape[-1]
    classes0 = [int(v) for v in first["classes"]]
    chunk = int(cfg.get("chunk", 32))
    depth = int(cfg.get("depth", 10))
    use_peak = bool(cfg.get("peak_curve", False))
    curve_dim = int(x0.shape[1] // 2) if use_peak else 0
    curve_scale = float(cfg.get("curve_scale", 1.0))
    seed_everything(int(cfg["seed"]))
    save_predictions = bool(cfg.get("save_predictions"))
    pred0 = None
    if s0_state is None:
        bundle = Bundle(
            channels, len(classes0), device, cfg.get("scale", 10.0), depth,
            peak_curve=use_peak, curve_dim=curve_dim, curve_scale=curve_scale,
        )
        print(f"session 0 contrast n {len(x0)} size {x0.size}", flush=True)
        bundle.contrast(x0, seed=int(cfg["seed"]))
        y0 = np.asarray([classes0.index(int(v)) for v in first["train_y"]], dtype=np.int64)
        _train(
            bundle, x0, y0, None, None, int(cfg["epochs_s0"]), int(cfg["batch_size"]),
            cfg["seed"], chunk, 0.0, None, False,
        )
        label_to_head = {label: index for index, label in enumerate(classes0)}
        pred0 = predict(bundle, to_ntc(first["test_x"]), chunk)
        score0, head0 = joint_accuracies(
            first["test_y"], pred0,
            np.asarray([], dtype=np.int64), np.asarray(classes0, dtype=np.int64),
        )
        memory_x, memory_y, quota = select_memory(
            bundle, x0, y0, int(cfg["memory_slots"]), chunk,
            str(cfg.get("mes_mode", "far")), int(cfg["seed"]),
        )
        s0_state = {
            "encoder": copy.deepcopy(bundle.encoder.state_dict()),
            "head": copy.deepcopy(bundle.head.state_dict()),
            "memory_x": memory_x,
            "memory_y": memory_y,
            "quota": quota,
            "label_to_head": label_to_head,
            "score0": score0,
            "channels": channels,
            "n_classes": len(classes0),
            "depth": depth,
            "peak_curve": use_peak,
            "curve_dim": curve_dim,
            "curve_scale": curve_scale,
            "curve_tau": _curve_tau(peak_curve(x0), first["train_y"], classes0) if use_peak else None,
        }
    else:
        bundle = Bundle(
            s0_state["channels"], s0_state["n_classes"], device, cfg.get("scale", 10.0),
            int(s0_state.get("depth", depth)),
            peak_curve=bool(s0_state.get("peak_curve", False)),
            curve_dim=int(s0_state.get("curve_dim", 0)),
            curve_scale=float(s0_state.get("curve_scale", curve_scale)),
        )
        bundle.encoder.load_state_dict(s0_state["encoder"])
        bundle.head.load_state_dict(s0_state["head"])
        memory_x = s0_state["memory_x"]
        memory_y = s0_state["memory_y"]
        quota = s0_state["quota"]
        score0 = s0_state["score0"]
    if save_predictions and pred0 is None:
        pred0 = predict(bundle, to_ntc(first["test_x"]), chunk)
        score0, head0 = joint_accuracies(
            first["test_y"], pred0,
            np.asarray([], dtype=np.int64), np.asarray(classes0, dtype=np.int64),
        )
    saved0 = {}
    if save_predictions:
        saved0 = _saved_predictions(
            first["test_y"], pred0, head0,
            first["train_y"], np.full(len(first["train_y"]), -1, dtype=np.int64),
            np.full(len(first["train_y"]), -1, dtype=np.int64), None,
        )
        print(f"session 0 per-class {_format_per_class(saved0['per_class'])}", flush=True)
    print(
        f"session 0 acc {score0['accuracy']:.4f} known {_fmt_score(score0['known_accuracy'])} "
        f"new {_fmt_score(score0['new_accuracy'])}",
        flush=True,
    )
    teacher = None
    if float(cfg.get("proto_coef", 0.0)) > 0:
        teacher = copy.deepcopy(bundle.encoder).to(device)
        teacher.eval()
        for parameter in teacher.parameters():
            parameter.requires_grad_(False)
    seen = list(classes0)
    rows = [{
        "session": 0,
        "classes": classes0,
        "score": score0,
        "registered_new": 0,
        "k": None,
        "silhouette": None,
        "scores": {},
        **saved0,
    }]
    minimum = int(cfg["min_register"])
    gate_name = str(cfg.get("gate") or "")
    for index, session in enumerate(sessions[1:], start=1):
        arrival = to_ntc(session["train_x"])
        n_old = int(bundle.head.weight.shape[0])
        found = {"k": 0, "silhouette": None, "scores": {}, "labels": np.zeros(len(arrival), dtype=np.int64)}
        band_labels = found["labels"]
        targets = None
        closable = None
        gate_info: dict = {}
        open_before = _open_ids(bundle, 0, n_old)
        if gate_name and len(arrival) < 5:
            raise RuntimeError(f"session {index} 到达窗口少于 5，门控无法登记")
        if cfg.get("no_discover"):
            targets = np.full(len(arrival), -1, dtype=np.int64)
            closable = []
            band_labels = targets.copy()
            found = {"k": 0, "silhouette": None, "scores": {}, "labels": band_labels}
            print(f"session {index} discover off", flush=True)
        elif len(arrival) >= 5 and cfg.get("cluster_register", True):
            if int(cfg.get("arrival_steps", 0)) > 0 and not cfg.get("probe") and not gate_name:
                print(f"session {index} arrival contrast {cfg['arrival_steps']}", flush=True)
                bundle.contrast(arrival, int(cfg["arrival_steps"]), seed=int(cfg["seed"]) + index)
            if gate_name:
                if cfg.get("probe"):
                    raise RuntimeError("门控必须关闭一次性探针")
                arrival_z = embed_numpy(bundle, arrival, chunk).numpy().astype(np.float64)
                if len(memory_x):
                    memory_z = embed_numpy(bundle, memory_x, chunk).numpy().astype(np.float64)
                    memory_labels = np.asarray(memory_y, dtype=np.int64)
                else:
                    memory_z = np.zeros((0, arrival_z.shape[1]), dtype=np.float64)
                    memory_labels = np.zeros(0, dtype=np.int64)
                head_ids, head_w = _head_matrix(bundle)
                memory_z, memory_labels = _filter_memory(memory_z, memory_labels, head_ids)
                targets = np.full(len(arrival), -1, dtype=np.int64)
                if gate_name == "cosine":
                    targets, gate_info = gate_cosine(arrival_z, memory_z, memory_labels, head_ids, head_w)
                elif gate_name == "center":
                    targets, gate_info = gate_center(arrival_z, memory_z, memory_labels)
                elif gate_name == "knn":
                    targets, gate_info = gate_knn(arrival_z, memory_z, memory_labels, head_ids, head_w)
                elif gate_name == "seeded":
                    gate_info = gate_seeded(
                        arrival_z, memory_z, memory_labels, int(cfg["m_max"]), float(cfg["sil_floor"]),
                        int(cfg["seed"]) + index,
                    )
                else:
                    raise RuntimeError(f"未知门控 {gate_name}")
                use_anchor = gate_name == "seeded" and bool(gate_info.get("anchor_used"))
                if use_anchor:
                    labels = np.asarray(gate_info.pop("labels"), dtype=np.int64)
                    anchor_heads = [int(value) for value in gate_info.pop("anchor_heads")]
                    band_labels = labels.copy()
                    found = {
                        "k": int(gate_info["anchor_m"]) + len(anchor_heads),
                        "silhouette": gate_info.get("anchor_silhouette"),
                        "scores": {},
                        "labels": labels,
                    }
                    extra_ids = []
                    for cluster in sorted(set(int(value) for value in labels.tolist())):
                        if cluster < len(anchor_heads):
                            targets[labels == cluster] = int(anchor_heads[cluster])
                            continue
                        if int(np.sum(labels == cluster)) >= minimum:
                            extra_ids.append(cluster)
                    if extra_ids:
                        bundle.head.expand(len(extra_ids))
                        for slot, cluster in enumerate(extra_ids):
                            targets[labels == cluster] = n_old + slot
                    closable = _open_ids(bundle, n_old)
                else:
                    if gate_name == "seeded":
                        targets = np.full(len(arrival), -1, dtype=np.int64)
                    unknown = np.flatnonzero(targets < 0)
                    if len(unknown) >= 5:
                        found = _cluster_features(arrival_z[unknown], cfg, index)
                        if cfg.get("bisect"):
                            found = bisect_labels(
                                arrival_z[unknown], found, int(cfg["m_max"]), minimum,
                                float(cfg["sil_floor"]), int(cfg["seed"]) + index,
                            )
                        if cfg.get("tight_clusters"):
                            tau = s0_state.get("curve_tau")
                            if tau is None:
                                raise RuntimeError("没有会话 0 的锋曲线紧密程度")
                            found["labels"], dropped = _drop_loose(arrival_z[unknown], found["labels"], float(tau), minimum)
                            print(f"session {index} loose {dropped} tau {float(tau):.4f}", flush=True)
                        sub_targets, closable = _register_unknown(
                            bundle, arrival_z[unknown], found["labels"], n_old, minimum,
                            int(cfg["m_max"]), str(cfg.get("head_init", "random")),
                        )
                        targets[unknown] = sub_targets
                        band_labels = np.full(len(arrival), -1, dtype=np.int64)
                        band_labels[unknown] = np.asarray(found["labels"], dtype=np.int64)
                    else:
                        closable = []
                        band_labels = np.full(len(arrival), -1, dtype=np.int64)
                        found = {"k": 0, "silhouette": None, "scores": {}, "labels": band_labels}
                print(
                    f"session {index} gate {gate_name} known {int(np.sum((targets >= 0) & (targets < n_old)))} "
                    f"opened {0 if closable is None else len(closable)}",
                    flush=True,
                )
            else:
                if cfg.get("cluster_raw"):
                    print(f"session {index} raw window", flush=True)
                    features_np = np.asarray(arrival, dtype=np.float32).reshape(len(arrival), -1)
                elif cfg.get("cluster_peak_only"):
                    print(f"session {index} peak curve only", flush=True)
                    features_np = peak_curve(arrival)
                elif cfg.get("probe"):
                    print(f"session {index} probe", flush=True)
                    features_np = probe_features(
                        arrival, device, int(cfg["seed"]) + 1000 + index, depth, peak_curve_on=use_peak,
                    )
                else:
                    features_np = embed_numpy(bundle, arrival, chunk).numpy()
                if cfg.get("oracle_k"):
                    true_k = len([int(v) for v in session["classes"]])
                    found = partition_fixed(features_np, true_k, int(cfg["m_max"]), int(cfg["seed"]) + index)
                    print(f"session {index} oracle {true_k} used {found['k']}", flush=True)
                else:
                    found = _cluster_features(features_np, cfg, index)
                if cfg.get("bisect"):
                    found = bisect_labels(features_np, found, int(cfg["m_max"]), minimum, float(cfg["sil_floor"]), cfg["seed"] + index)
                band_labels = np.asarray(found["labels"], dtype=np.int64).copy()
                if cfg.get("tight_clusters"):
                    tau = s0_state.get("curve_tau")
                    if tau is None:
                        raise RuntimeError("没有会话 0 的锋曲线紧密程度")
                    found["labels"], dropped = _drop_loose(features_np, found["labels"], float(tau), minimum)
                    print(f"session {index} loose {dropped} tau {float(tau):.4f}", flush=True)
                print(f"session {index} k {found['k']} silhouette {found['silhouette']}", flush=True)
                closable = None
                if cfg.get("occupy_mode") == "center":
                    targets, new_heads = _occupy_center(
                        bundle, n_old, arrival, found["labels"], minimum, chunk, int(cfg["m_max"]),
                    )
                    closable = new_heads
                    print(f"session {index} opened {len(new_heads)}", flush=True)
                else:
                    bundle.head.expand(int(cfg["m_max"]))
                    features = torch.as_tensor(features_np, dtype=torch.float32)
                    targets = _occupy(bundle, n_old, arrival, found["labels"], features, minimum, cfg.get("head_init", "mean"))
            if (not gate_name) and cfg.get("align"):
                _align_epoch(
                    bundle, torch.as_tensor(arrival, dtype=torch.float32, device=device), targets,
                    memory_x, memory_y, int(cfg["batch_size"]), cfg["seed"] + index,
                    bool(cfg.get("orthogonal")), n_old,
                )
        prototypes = None
        if teacher is not None:
            prototypes = _prototypes(teacher, bundle, memory_x, memory_y, n_old, chunk)
        _train(
            bundle, memory_x, memory_y, None if targets is None else arrival, targets,
            int(cfg["epochs_s1"]), int(cfg["batch_size"]), cfg["seed"] + index, chunk,
            float(cfg.get("proto_coef", 0.0)), prototypes, bool(cfg.get("memory_old_only", False)),
            joint_step=bool(cfg.get("joint_step")), orthogonal=bool(cfg.get("orthogonal")), n_old=n_old,
            orthogonal_each_step=bool(cfg.get("orthogonal_each_step", True)),
            sample_ce=bool(cfg.get("sample_ce", False)),
            replay=not bool(cfg.get("no_memory")),
        )
        if targets is None:
            registered = np.asarray([], dtype=np.int64)
            fresh_x = np.zeros((0, *arrival.shape[1:]), dtype=np.float32)
            fresh_y = np.zeros(0, dtype=np.int64)
            packet_pred = np.full(len(arrival), -1, dtype=np.int64)
        else:
            if cfg.get("no_confirm"):
                registered, fresh_x, fresh_y = _keep_assigned(arrival, targets)
            else:
                registered, fresh_x, fresh_y = _confirm(bundle, arrival, targets, minimum, chunk, closable)
            packet_pred = predict(bundle, arrival, chunk)
            if gate_name:
                still_open = set(_open_ids(bundle, 0, n_old))
                closed_old = [head for head in open_before if head not in still_open]
                if closed_old:
                    raise RuntimeError(f"session {index} 旧头被确认关掉 {closed_old}")
                if len(fresh_y) and bool(np.any(np.asarray(fresh_y) < n_old)):
                    raise RuntimeError(f"session {index} 已知窗口写入了旧头记忆")
        test_pred = predict(bundle, to_ntc(session["test_x"]), chunk)
        score, head_now = joint_accuracies(
            session["test_y"], test_pred,
            np.asarray(seen, dtype=np.int64), np.asarray(session["classes"], dtype=np.int64),
        )
        leaked = leak_in(session["train_y"], packet_pred, np.asarray(seen), n_old) if targets is not None else float("nan")
        saved = {}
        gate_counts = {}
        if gate_name and targets is not None:
            legal = [-1, *open_before, *(closable or [])]
            gate_counts = _flow_counts(
                session["train_y"], targets, seen, [int(v) for v in session["classes"]], n_old, legal,
            )
            gate_counts["n_old"] = int(n_old)
            gate_counts["legal_targets"] = legal
            gate_counts["known_fraction"] = gate_info.get("known_fraction", gate_counts["known_fraction"])
            for key in (
                "tau", "radii", "max_radius", "n_overlap", "n_agree_pass", "n_knn_only",
                "n_head_only", "n_agree_reject", "anchor_used", "anchor_fallback", "anchor_m",
                "anchor_silhouette", "n_anchor_assigned",
            ):
                if key in gate_info:
                    gate_counts[key] = gate_info[key]
        if save_predictions:
            saved = _saved_predictions(
                session["test_y"], test_pred, head_now,
                session["train_y"], band_labels, packet_pred, [int(v) for v in session["classes"]],
                None if targets is None else targets,
            )
            fresh = (saved.get("cluster_quality") or {}).get("new") or {"ari": None, "nmi": None, "purity": None}
            print(
                f"session {index} per-class {_format_per_class(saved['per_class'])}",
                flush=True,
            )
            print(
                f"session {index} cluster new ari {_fmt_score(fresh['ari'])} "
                f"nmi {_fmt_score(fresh['nmi'])} purity {_fmt_score(fresh['purity'])}",
                flush=True,
            )
        print(
            f"session {index} acc {score['accuracy']:.4f} known {_fmt_score(score['known_accuracy'])} "
            f"new {_fmt_score(score['new_accuracy'])} registered {len(registered)}",
            flush=True,
        )
        active = [head for head in range(int(bundle.head.weight.shape[0])) if float(bundle.head.open[head]) > 0]
        frozen_quota = int(s0_state["quota"]) if cfg.get("static_quota") else None
        memory_x, memory_y, quota = requota(
            bundle, memory_x, memory_y, fresh_x, fresh_y, active, int(cfg["memory_slots"]), chunk,
            str(cfg.get("mes_mode", "far")), int(cfg["seed"]) + index, fixed_quota=frozen_quota,
        )
        row = {
            "session": index,
            "classes": [int(v) for v in session["classes"]],
            "score": score,
            "registered_new": int(len(registered)),
            "k": None if found["k"] == 0 else int(found["k"]),
            "silhouette": found["silhouette"],
            "scores": found.get("scores") or {},
            "max_cluster": int(np.bincount(np.asarray(found["labels"], dtype=np.int64)[np.asarray(found["labels"]) >= 0]).max()) if np.any(np.asarray(found.get("labels", [])) >= 0) else 0,
            "leak_in": leaked,
            "n_memory": int(len(memory_y)),
            "quota": int(quota),
            **gate_counts,
            **saved,
        }
        if "oracle_k" in found:
            row["oracle_k"] = int(found["oracle_k"])
        if (use_peak or cfg.get("report_bands")) and targets is not None:
            row["cluster_bands"] = _cluster_bands(band_labels, session["train_y"])
        rows.append(row)
        seen.extend(int(v) for v in session["classes"])
    accuracies = [row["score"]["accuracy"] for row in rows]
    result = {
        "dataset": cfg.get("dataset", ""),
        "version": cfg.get("version", ""),
        "m_max": int(cfg["m_max"]),
        "sessions": rows,
        "mean_accuracy": float(np.mean(accuracies)),
        "memory_quota_last": int(quota),
    }
    if save_predictions:
        result["forgetting"] = _forgetting(rows)
        result["mean_forgetting"] = float(np.mean(list(result["forgetting"].values()))) if result["forgetting"] else float("nan")
        print(f"forget mean {_fmt_score(result['mean_forgetting'])}", flush=True)
    print("mean " + " ".join(f"{value:.4f}" for value in accuracies) + f" avg {result['mean_accuracy']:.4f}", flush=True)
    return result, s0_state
