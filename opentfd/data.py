"""CharacterTrajectories windows and the split TGCD already trained."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def load_character_trajectories(tgcd_root: Path):
    cache = tgcd_root / "data" / "CharacterTrajectories_T119.npz"
    split_path = tgcd_root / "runs" / "CharacterTrajectories" / "seed0" / "split.json"
    stored = np.load(cache)
    x = stored["x"].astype(np.float32)
    y = stored["y"].astype(np.int64)
    if x.ndim != 3:
        raise RuntimeError("R0 停止：样本没有时间轴，不能把特征列当成时间。")
    split = json.loads(split_path.read_text(encoding="utf-8"))
    return x, y, split


def five_sessions(x: np.ndarray, y: np.ndarray, n_sessions: int = 5, test_ratio: float = 0.25, seed: int = 0):
    """Five sessions. Classes are split evenly. Session 0 is labeled and has no unknown class."""
    from sklearn.model_selection import train_test_split

    y = np.asarray(y)
    indices = np.arange(len(y))
    train_idx, test_idx = train_test_split(indices, test_size=test_ratio, stratify=y, random_state=seed)
    classes = np.sort(np.unique(y))
    base, extra = divmod(len(classes), n_sessions)
    sizes = [base + 1] * extra + [base] * (n_sessions - extra)
    sessions = []
    cursor = 0
    seen: list[int] = []
    for size in sizes:
        group = classes[cursor : cursor + size]
        cursor += size
        train_rows = train_idx[np.isin(y[train_idx], group)]
        seen.extend(int(v) for v in group)
        test_rows = test_idx[np.isin(y[test_idx], np.asarray(seen, dtype=np.int64))]
        sessions.append(
            {
                "classes": [int(v) for v in group],
                "train_x": x[train_rows],
                "train_y": y[train_rows],
                "test_x": x[test_rows],
                "test_y": y[test_rows],
            }
        )
    return sessions


def character_sessions(x: np.ndarray, y: np.ndarray, n_sessions: int = 5, test_ratio: float = 0.25, seed: int = 0):
    return five_sessions(x, y, n_sessions, test_ratio, seed)


def take(x: np.ndarray, y: np.ndarray, indices, head_of: dict[str, int] | None = None):
    index = np.asarray(indices, dtype=np.int64)
    windows = x[index]
    labels = y[index]
    if head_of is None:
        return windows, labels
    heads = np.asarray([head_of[str(int(label))] for label in labels], dtype=np.int64)
    return windows, heads
