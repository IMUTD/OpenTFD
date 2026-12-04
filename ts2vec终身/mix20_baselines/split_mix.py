"""Seed-2026 mixed arrivals. Test indices never enter a train pool.

Five public sets: stratified 25% test, then about 20% of each later arrival is
moved backward from earlier train pools. Vibration: 200 test windows per class,
then 500 session-0 train windows and 80 new + 20 old in each later arrival.
Unselected Vibration train candidates stay outside both pools.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import train_test_split

SEED = 2026


@dataclass
class Packet:
    session: int
    train_idx: np.ndarray
    new_idx: np.ndarray
    old_idx: np.ndarray
    classes: list[int]


@dataclass
class BuiltSplit:
    name: str
    y: np.ndarray
    test_idx: np.ndarray
    packets: list[Packet]
    mean: np.ndarray
    std: np.ndarray

    def train_pools(self) -> list[np.ndarray]:
        return [p.train_idx for p in self.packets]

    def cumulative_test(self, session: int) -> np.ndarray:
        seen = {c for packet in self.packets[: session + 1] for c in packet.classes}
        return np.array([int(i) for i in self.test_idx if int(self.y[i]) in seen], dtype=np.int64)


def class_groups(n_classes: int, sessions: int = 5) -> list[list[int]]:
    base, extra = divmod(n_classes, sessions)
    sizes = [base + (1 if i < extra else 0) for i in range(sessions)]
    groups: list[list[int]] = []
    start = 0
    for size in sizes:
        groups.append(list(range(start, start + size)))
        start += size
    return groups


def _public_split(y: np.ndarray, seed: int) -> BuiltSplit:
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    index = np.arange(len(y))
    train_idx, test_idx = train_test_split(
        index, test_size=0.25, stratify=y, random_state=seed
    )
    train_idx = np.asarray(train_idx, dtype=np.int64)
    test_idx = np.asarray(test_idx, dtype=np.int64)
    groups = class_groups(int(len(np.unique(y))))
    pools = []
    for group in groups:
        chosen = {int(c) for c in group}
        pools.append(np.array([int(i) for i in train_idx if int(y[i]) in chosen], dtype=np.int64))
    rng = np.random.RandomState(seed)
    moved: dict[int, np.ndarray] = {}
    for session in range(4, 0, -1):
        n_old = int(round(len(pools[session]) * 0.2 / 0.8))
        earlier = np.concatenate(pools[:session]) if session else np.array([], dtype=np.int64)
        if n_old > len(earlier):
            raise RuntimeError(f"session {session} asked for {n_old} old windows, only {len(earlier)} remain")
        old_idx = np.asarray(rng.choice(earlier, size=n_old, replace=False), dtype=np.int64)
        taken = {int(i) for i in old_idx}
        for earlier_session in range(session):
            pools[earlier_session] = np.array(
                [int(i) for i in pools[earlier_session] if int(i) not in taken], dtype=np.int64
            )
        moved[session] = old_idx
    packets = []
    for session, group in enumerate(groups):
        new_idx = pools[session]
        old_idx = moved.get(session, np.array([], dtype=np.int64))
        train = np.concatenate([new_idx, old_idx]) if len(old_idx) else new_idx
        packets.append(
            Packet(session=session, train_idx=train, new_idx=new_idx, old_idx=old_idx, classes=list(group))
        )
    return BuiltSplit(name="", y=y, test_idx=test_idx, packets=packets, mean=np.array([]), std=np.array([]))


def _vibration_split(y: np.ndarray, seed: int) -> BuiltSplit:
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    rng = np.random.RandomState(seed)
    test_parts = []
    for cls in range(20):
        rows = np.flatnonzero(y == cls)
        test_parts.append(np.asarray(rng.choice(rows, size=200, replace=False), dtype=np.int64))
    test_idx = np.concatenate(test_parts)
    test_set = {int(i) for i in test_idx}
    train_cand = np.array([i for i in range(len(y)) if i not in test_set], dtype=np.int64)
    groups = class_groups(20)
    pools = []
    for group in groups:
        chosen = {int(c) for c in group}
        pools.append(np.array([int(i) for i in train_cand if int(y[i]) in chosen], dtype=np.int64))
    moved: dict[int, np.ndarray] = {}
    kept_new: dict[int, np.ndarray] = {}
    for session in range(4, 0, -1):
        own = pools[session]
        new_idx = np.asarray(rng.choice(own, size=80, replace=False), dtype=np.int64)
        taken_new = {int(i) for i in new_idx}
        pools[session] = np.array([int(i) for i in own if int(i) not in taken_new], dtype=np.int64)
        earlier = np.concatenate(pools[:session])
        old_idx = np.asarray(rng.choice(earlier, size=20, replace=False), dtype=np.int64)
        taken_old = {int(i) for i in old_idx}
        for earlier_session in range(session):
            pools[earlier_session] = np.array(
                [int(i) for i in pools[earlier_session] if int(i) not in taken_old], dtype=np.int64
            )
        kept_new[session] = new_idx
        moved[session] = old_idx
    session0 = np.asarray(rng.choice(pools[0], size=500, replace=False), dtype=np.int64)
    packets = [
        Packet(
            session=0,
            train_idx=session0,
            new_idx=session0,
            old_idx=np.array([], dtype=np.int64),
            classes=groups[0],
        )
    ]
    for session in range(1, 5):
        new_idx = kept_new[session]
        old_idx = moved[session]
        packets.append(
            Packet(
                session=session,
                train_idx=np.concatenate([new_idx, old_idx]),
                new_idx=new_idx,
                old_idx=old_idx,
                classes=groups[session],
            )
        )
    return BuiltSplit(name="Vibration", y=y, test_idx=test_idx, packets=packets, mean=np.array([]), std=np.array([]))


def build_indices(name: str, y: np.ndarray, seed: int = SEED) -> BuiltSplit:
    split = _vibration_split(y, seed) if name == "Vibration" else _public_split(y, seed)
    split.name = name
    return split


def intersection_counts(split: BuiltSplit) -> dict[str, int]:
    test = {int(i) for i in split.test_idx}
    pools = [{int(i) for i in packet.train_idx} for packet in split.packets]
    counts = {
        "test_s0": len(test & pools[0]),
    }
    for session in range(1, 5):
        counts[f"test_s{session}"] = len(test & pools[session])
        counts[f"s0_s{session}"] = len(pools[0] & pools[session])
    for left in range(1, 5):
        for right in range(left + 1, 5):
            counts[f"s{left}_s{right}"] = len(pools[left] & pools[right])
    return counts


def flatten_windows(x: np.ndarray) -> np.ndarray:
    array = np.asarray(x, dtype=np.float32)
    if array.ndim == 2:
        array = array[:, None, :]
    if array.ndim != 3:
        raise ValueError(f"expected (N,T) or (N,C,T), got {array.shape}")
    return np.ascontiguousarray(array.reshape(array.shape[0], -1))


def session0_stats(flat: np.ndarray, train_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rows = flat[np.asarray(train_idx, dtype=np.int64)]
    mean = rows.mean(axis=0).astype(np.float32)
    std = rows.std(axis=0).astype(np.float32)
    std = np.where(std == 0, np.float32(1.0), std).astype(np.float32)
    return mean, std


def raster_rows(flat: np.ndarray, mean: np.ndarray, std: np.ndarray, size: int = 224) -> np.ndarray:
    """Z-score, zero-pad to the next square, nearest-neighbor to size, copy to 3 channels."""
    scaled = ((flat - mean) / std).astype(np.float32)
    width = int(scaled.shape[1])
    side = int(np.ceil(np.sqrt(width)))
    padded = np.zeros((len(scaled), side * side), dtype=np.float32)
    padded[:, :width] = scaled
    grid = padded.reshape(len(scaled), side, side)
    index = np.floor(np.arange(size) * side / size).astype(np.int64)
    image = grid[:, index][:, :, index]
    return np.repeat(image[:, None, :, :], 3, axis=1)


EXPECT = {
    "Fungi": [
        (16, 0, [], 10),
        (25, 6, [0, 2, 3], 20),
        (27, 7, [1, 2, 3, 4, 6, 7], 31),
        (27, 7, [0, 1, 3, 5, 8, 11], 41),
        (30, 8, [0, 3, 9, 10, 11, 12, 13, 14], 51),
    ],
    "GestureMidAirD1": [
        (38, 0, [], 20),
        (39, 10, [0, 1, 2, 3, 4], 36),
        (40, 10, [3, 4, 5, 6, 9, 10], 52),
        (44, 11, [0, 2, 4, 8, 11, 12, 13, 14], 69),
        (49, 12, [3, 8, 9, 11, 12, 13, 17, 18, 19], 85),
    ],
    "SwedishLeaf": [
        (92, 0, [], 57),
        (128, 32, [0, 1, 2], 114),
        (140, 35, [0, 1, 2, 3, 4, 5], 171),
        (163, 41, list(range(9)), 227),
        (170, 42, [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11], 282),
    ],
    "CharacterTrajectories": [
        (270, 0, [], 153),
        (349, 87, [0, 1, 2, 3], 310),
        (355, 89, list(range(8)), 441),
        (354, 88, list(range(12)), 568),
        (441, 110, list(range(16)), 715),
    ],
    "DSA": [
        (820, 0, [], 480),
        (1112, 278, [0, 1, 2, 3], 960),
        (1247, 312, list(range(8)), 1440),
        (1377, 344, list(range(12)), 1920),
        (1080, 270, list(range(16)), 2280),
    ],
    "Vibration": [
        (500, 0, [], 800),
        (80, 20, [0, 1, 2, 3], 1600),
        (80, 20, list(range(8)), 2400),
        (80, 20, [0, 1, 2, 3, 4, 5, 7, 9, 11], 3200),
        (80, 20, [1, 2, 3, 4, 6, 7, 9, 10, 11, 12, 13, 14, 15], 4000),
    ],
}

VIBRATION_NEW_COUNTS = {
    0: {0: 99, 1: 88, 2: 100, 3: 213},
    1: {4: 29, 5: 21, 6: 16, 7: 14},
    2: {8: 26, 9: 15, 10: 19, 11: 20},
    3: {12: 16, 13: 22, 14: 16, 15: 26},
    4: {16: 23, 17: 18, 18: 15, 19: 24},
}


def _counts(y: np.ndarray, index: np.ndarray) -> dict[int, int]:
    values, counts = np.unique(y[index], return_counts=True)
    return {int(v): int(c) for v, c in zip(values, counts)}


def assert_split(split: BuiltSplit) -> dict[str, int]:
    expected = EXPECT[split.name]
    problems = []
    for packet, (n_new, n_old, old_classes, n_test) in zip(split.packets, expected):
        if len(packet.new_idx) != n_new or len(packet.old_idx) != n_old:
            problems.append(
                f"{split.name} s{packet.session} windows {len(packet.new_idx)}+{len(packet.old_idx)} != {n_new}+{n_old}"
            )
        got_old = sorted({int(split.y[i]) for i in packet.old_idx})
        if got_old != list(old_classes):
            problems.append(f"{split.name} s{packet.session} old classes {got_old} != {list(old_classes)}")
        if len(split.cumulative_test(packet.session)) != n_test:
            problems.append(
                f"{split.name} s{packet.session} test {len(split.cumulative_test(packet.session))} != {n_test}"
            )
    if split.name == "Vibration":
        for session, counts in VIBRATION_NEW_COUNTS.items():
            got = _counts(split.y, split.packets[session].new_idx)
            if got != counts:
                problems.append(f"Vibration s{session} new-class counts {got} != {counts}")
    crossings = intersection_counts(split)
    bad = {key: value for key, value in crossings.items() if value != 0}
    if bad:
        problems.append(f"{split.name} intersections {bad}")
    train_ids = [int(i) for packet in split.packets for i in packet.train_idx]
    if len(train_ids) != len(set(train_ids)):
        problems.append(f"{split.name} duplicated train index")
    if problems:
        raise RuntimeError("; ".join(problems))
    return crossings
