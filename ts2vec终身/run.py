"""Formal lifelong run: six datasets, five seeds, one joint match per test packet.

Memory is fixed at 250. The split seed and the model seed are the same value.
Test indices never enter a train pool, and session accuracies are checked
against a second joint Hungarian match before anything is written.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cluster_bench"))
sys.path.insert(0, str(ROOT / "opentfd"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from datautil import load_dataset  # noqa: E402
from loop import run_lifelong, seed_everything  # noqa: E402
from metrics import joint_accuracies  # noqa: E402
from mix20_baselines.split_mix import build_indices, intersection_counts  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "runs" / "formal"
DATASETS = [
    "Vibration",
    "DSA",
    "CharacterTrajectories",
    "SwedishLeaf",
    "GestureMidAirD1",
    "Fungi",
]
DEFAULT_SEEDS = [2022, 2023, 2024, 2025, 2026]
MEMORY_SLOTS = 250
SHAPES = {
    "Fungi": (1, 201),
    "GestureMidAirD1": (1, 360),
    "SwedishLeaf": (1, 128),
    "CharacterTrajectories": (3, 119),
    "DSA": (45, 125),
    "Vibration": (1, 1024),
}
ARRAY_KEYS = ("test_y", "test_pred", "arrival_y", "arrival_cluster", "arrival_pred")
KNOBS = {
    "sil_floor": 0.1,
    "depth": 10,
    "k_rule": "max",
    "proto_coef": 0.0,
    "epochs_s0": 40,
    "epochs_s1": 30,
    "min_register": 5,
    "arrival_steps": 0,
    "head_init": "random",
    "memory_old_only": False,
    "batch_size": 128,
    "chunk": 32,
    "joint_step": True,
    "probe": True,
    "align": False,
    "bisect": False,
    "orthogonal": True,
    "stable_k": False,
    "peak_curve": True,
    "cluster_peak_only": False,
    "tight_clusters": False,
    "occupy_mode": "label",
    "curve_scale": 1.0,
    "m_max": 8,
    "save_predictions": True,
    "memory_slots": MEMORY_SLOTS,
}


def _plain(value):
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return None if not np.isfinite(number) else number
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    return value


def _check_split(split) -> None:
    crossings = intersection_counts(split)
    bad = {key: value for key, value in crossings.items() if value != 0}
    if bad:
        raise RuntimeError(f"{split.name} intersections {bad}")
    train_ids = [int(i) for packet in split.packets for i in packet.train_idx]
    if len(train_ids) != len(set(train_ids)):
        raise RuntimeError(f"{split.name} duplicated train index")
    test_ids = {int(i) for i in split.test_idx}
    if set(train_ids) & test_ids:
        raise RuntimeError(f"{split.name} train index in test")


def _sessions(name: str, x: np.ndarray, y: np.ndarray, seed: int) -> list[dict]:
    seed_everything(seed)
    split = build_indices(name, y, seed)
    _check_split(split)
    sessions = []
    for packet in split.packets:
        test_idx = split.cumulative_test(packet.session)
        sessions.append(
            {
                "classes": list(packet.classes),
                "train_x": x[packet.train_idx],
                "train_y": y[packet.train_idx],
                "test_x": x[test_idx],
                "test_y": y[test_idx],
            }
        )
    return sessions


def _check_joint(result: dict) -> None:
    seen: list[int] = []
    for row in result["sessions"]:
        if "test_y" not in row or "test_pred" not in row:
            raise RuntimeError(f"session {row.get('session')} has no saved predictions")
        new_labels = [int(value) for value in row["classes"]]
        score, _head = joint_accuracies(
            np.asarray(row["test_y"]),
            np.asarray(row["test_pred"]),
            np.asarray(seen, dtype=np.int64),
            np.asarray(new_labels, dtype=np.int64),
        )
        stored = float(row["score"]["accuracy"])
        fresh = float(score["accuracy"])
        if not np.isfinite(stored) or not np.isfinite(fresh) or abs(stored - fresh) > 1e-12:
            raise RuntimeError(
                f"session {row.get('session')} joint accuracy {fresh} != stored {stored}"
            )
        seen.extend(new_labels)


def _destination(name: str, seed: int) -> Path:
    return OUT_DIR / f"s{seed}" / f"m{MEMORY_SLOTS}" / f"{name}.json"


def _write_predictions(result: dict, out: Path) -> None:
    payload = {}
    for row in result["sessions"]:
        session = int(row["session"])
        for key in ARRAY_KEYS:
            payload[f"s{session}_{key}"] = np.asarray(row.pop(key), dtype=np.int64)
    pred_path = out.with_name("pred.npz")
    temporary = pred_path.with_suffix(".writing.npz")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **payload)
    temporary.replace(pred_path)


def _run_one(name: str, sessions: list[dict], seed: int) -> None:
    out = _destination(name, seed)
    pred_path = out.with_name("pred.npz")
    if out.is_file() and pred_path.is_file():
        print(f"skip finished {name} seed {seed}", flush=True)
        return
    batch = int(KNOBS["batch_size"])
    while True:
        cfg = dict(KNOBS)
        cfg.update(
            {
                "dataset": name,
                "version": "formal",
                "sessions": sessions,
                "batch_size": batch,
                "seed": seed,
            }
        )
        print(f"{name} seed {seed} memory {MEMORY_SLOTS} batch {batch}", flush=True)
        try:
            seed_everything(seed)
            result, _state = run_lifelong(cfg, None)
            break
        except RuntimeError as exc:
            text = str(exc).lower()
            if ("out of memory" not in text and "memory allocation" not in text) or batch <= 2:
                raise
            print(f"{name} seed {seed} OOM at batch {batch}", flush=True)
            batch //= 2
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    result.update(
        {
            "split": f"mix{seed}",
            "seed": seed,
            "memory_slots": MEMORY_SLOTS,
            "scoring": "joint",
            "peak_curve": True,
            "probe": True,
            "batch_size": batch,
        }
    )
    _check_joint(result)
    out.parent.mkdir(parents=True, exist_ok=True)
    _write_predictions(result, out)
    temporary = out.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(_plain(result), ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(out)
    accuracies = [float(row["score"]["accuracy"]) for row in result["sessions"]]
    print(
        f"ready {name} seed {seed} "
        + " ".join(f"{value:.4f}" for value in accuracies)
        + f" avg {float(result['mean_accuracy']):.4f}",
        flush=True,
    )


def _parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Formal lifelong run on six datasets.")
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS, metavar="SEED")
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse(argv)
    seeds = [int(seed) for seed in args.seeds]
    if len(seeds) < 1 or len(set(seeds)) != len(seeds):
        raise RuntimeError(f"种子至少 1 颗且不能重复，得到 {seeds}")
    print(
        f"datasets {', '.join(args.datasets)} seeds {seeds} memory {MEMORY_SLOTS}",
        flush=True,
    )
    for name in args.datasets:
        x, y = load_dataset(name)
        if tuple(x.shape[1:]) != SHAPES[name]:
            raise RuntimeError(f"{name} 形状是 {tuple(x.shape[1:])}")
        for seed in seeds:
            sessions = _sessions(name, x, y, seed)
            for index, session in enumerate(sessions):
                print(
                    f"{name} seed {seed} s{index} classes={session['classes']} "
                    f"train={len(session['train_y'])} test={len(session['test_y'])}",
                    flush=True,
                )
            _run_one(name, sessions, seed)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    print("formal run finished", flush=True)


if __name__ == "__main__":
    main()
