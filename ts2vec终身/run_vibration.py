"""Run the kept v15 method on Vibration only.

The session rule is the same one used for the other datasets of this method:
seed 0, 25% stratified test, classes split evenly across five sessions.
This does not change DATA_ORDER and does not rewrite 结果.md or 结果_ctdsa.md.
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

HERE = Path(__file__).resolve().parent
OUT = HERE / "runs" / "v15_vibration" / "Vibration.json"
NAME = "Vibration"
M_MAX = 4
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


def main() -> None:
    x, y = load_dataset(NAME)
    if tuple(x.shape[1:]) != (1, 1024):
        raise RuntimeError(f"{NAME} 形状是 {tuple(x.shape[1:])}")
    sessions = five_sessions(x, y, seed=0)
    sizes = [len(session["classes"]) for session in sessions]
    if max(sizes) != M_MAX or sizes != [M_MAX] * 5:
        raise RuntimeError(f"{NAME} 每会话类别数是 {sizes}")
    for session in sessions:
        print(
            f"s{sessions.index(session)} classes={session['classes']} "
            f"train={len(session['train_y'])} test={len(session['test_y'])}",
            flush=True,
        )
    cfg = dict(KNOBS)
    cfg["dataset"] = NAME
    cfg["version"] = "v15"
    cfg["sessions"] = sessions
    cfg["m_max"] = M_MAX
    torch.manual_seed(int(cfg["seed"]))
    result, _state = run_lifelong(cfg, None)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(_plain(result), ensure_ascii=False, indent=2), encoding="utf-8")
    accuracies = [row["score"]["accuracy"] for row in result["sessions"]]
    print(
        "saved "
        + str(OUT)
        + " "
        + " ".join(f"{value:.4f}" for value in accuracies)
        + f" avg {float(np.mean(accuracies)):.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
