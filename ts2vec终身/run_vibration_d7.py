"""Rerun Vibration with a shorter encoder and a lower silhouette floor.

Depth 7 keeps the representation at 320 and brings the receptive field near 1024.
The silhouette floor is 0.18. Windows come from the seed-2026 mixed split.
This does not rewrite the earlier Vibration result.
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
from loop import run_lifelong  # noqa: E402
from mix20_baselines.split_mix import SEED, assert_split, build_indices  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "runs" / "v15_vib_d7" / "Vibration.json"
KNOBS = {
    "sil_floor": 0.18,
    "depth": 7,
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


def main() -> None:
    if OUT.is_file():
        print("skip finished Vibration", flush=True)
        return
    x, y = load_dataset("Vibration")
    if tuple(x.shape[1:]) != (1, 1024):
        raise RuntimeError(f"Vibration 形状是 {tuple(x.shape[1:])}")
    split = build_indices("Vibration", y, SEED)
    assert_split(split)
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
    sizes = [len(session["classes"]) for session in sessions]
    if max(sizes) != 4:
        raise RuntimeError(f"Vibration m_max 是 {max(sizes)}")
    for index, session in enumerate(sessions):
        print(
            f"Vibration s{index} classes={session['classes']} "
            f"train={len(session['train_y'])} test={len(session['test_y'])}",
            flush=True,
        )
    cfg = dict(KNOBS)
    cfg.update({"dataset": "Vibration", "version": "v15-d7", "sessions": sessions, "m_max": 4})
    print(f"split mix seed {SEED} sil_floor {cfg['sil_floor']} depth {cfg['depth']}", flush=True)
    torch.manual_seed(int(cfg["seed"]))
    result, _state = run_lifelong(cfg, None)
    result["sil_floor"] = cfg["sil_floor"]
    result["depth"] = cfg["depth"]
    result["split"] = "mix2026"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(_plain(result), ensure_ascii=False, indent=2), encoding="utf-8")
    accuracies = [row["score"]["accuracy"] for row in result["sessions"]]
    print(
        "ready Vibration " + " ".join(f"{value:.4f}" for value in accuracies) + f" avg {result['mean_accuracy']:.4f}",
        flush=True,
    )
    print("training finished", flush=True)


if __name__ == "__main__":
    main()
