"""Rerun the kept v15 method on every dataset of this method, plus Vibration.

Session rule stays seed 0, 25% stratified test, classes split evenly.
This does not change the shared dataset order and does not rewrite the result notes.
"""

from __future__ import annotations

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
from data import five_sessions  # noqa: E402
from loop import run_lifelong  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "runs" / "v15_rerun"
DATASETS = [
    "Vibration",
    "DSA",
    "CharacterTrajectories",
    "SwedishLeaf",
    "GestureMidAirD1",
    "Fungi",
]
M_MAX = {
    "Fungi": 4,
    "GestureMidAirD1": 6,
    "SwedishLeaf": 3,
    "CharacterTrajectories": 4,
    "DSA": 4,
    "Vibration": 4,
}
SHAPES = {
    "Fungi": (1, 201),
    "GestureMidAirD1": (1, 360),
    "SwedishLeaf": (1, 128),
    "CharacterTrajectories": (3, 119),
    "DSA": (45, 125),
    "Vibration": (1, 1024),
}
KNOBS = {
    "sil_floor": 0.25,
    "k_rule": "max",
    "proto_coef": 0.0,
    "epochs_s0": 40,
    "epochs_s1": 30,
    "min_register": 5,
    "arrival_steps": 0,
    "head_init": "random",
    "memory_old_only": False,
    "batch_size": 128,
    "memory_slots": 2000,
    "seed": 0,
    "chunk": 32,
    "joint_step": True,
    "probe": True,
    "align": False,
    "bisect": False,
    "orthogonal": True,
    "stable_k": False,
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
    return value


def _one(name: str) -> None:
    destination = OUT_DIR / f"{name}.json"
    if destination.is_file():
        print(f"skip finished {name}", flush=True)
        return
    x, y = load_dataset(name)
    if tuple(x.shape[1:]) != SHAPES[name]:
        raise RuntimeError(f"{name} 形状是 {tuple(x.shape[1:])}")
    sessions = five_sessions(x, y, seed=0)
    sizes = [len(session["classes"]) for session in sessions]
    if max(sizes) != M_MAX[name]:
        raise RuntimeError(f"{name} m_max 是 {max(sizes)}")
    for index, session in enumerate(sessions):
        print(
            f"{name} s{index} classes={session['classes']} "
            f"train={len(session['train_y'])} test={len(session['test_y'])}",
            flush=True,
        )
    cfg = dict(KNOBS)
    cfg.update({"dataset": name, "version": "v15", "sessions": sessions, "m_max": M_MAX[name]})
    torch.manual_seed(int(cfg["seed"]))
    result, _state = run_lifelong(cfg, None)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(_plain(result), ensure_ascii=False, indent=2), encoding="utf-8")
    accuracies = [row["score"]["accuracy"] for row in result["sessions"]]
    print(
        f"ready {name} " + " ".join(f"{value:.4f}" for value in accuracies) + f" avg {result['mean_accuracy']:.4f}",
        flush=True,
    )


def main() -> None:
    print("datasets " + ", ".join(DATASETS), flush=True)
    for name in DATASETS:
        _one(name)
    print("training finished", flush=True)


if __name__ == "__main__":
    main()
