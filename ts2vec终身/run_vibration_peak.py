"""Vibration only, with the spectral peak curve joined to the 320-d vector.

Knobs match the selected mixed-split run sil0p10_d10_m8_kmax_r5.
The split seed and the model seed are both 2026.
This writes a new result and does not touch the earlier Vibration files.
"""

from __future__ import annotations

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
from loop import run_lifelong  # noqa: E402
from mix20_baselines.split_mix import SEED, assert_split, build_indices  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "runs" / "v15_mix2026_peak" / "Vibration.json"
BANDS = [
    "0-5hz", "5-5hz", "5-10hz", "10-10hz", "10-15hz", "15-15hz", "15-20hz", "20-20hz",
    "20-25hz", "25-25hz", "25-30hz", "30-30hz", "30-35hz", "35-35hz", "35-40hz", "40-40hz",
    "40-45hz", "45-45hz", "45-50hz", "50-50hz",
]
BASELINE = {
    "accuracy": [0.9800, 0.5456, 0.5058, 0.4559, 0.4570],
    "mean": 0.5889,
    "k": [None, 5, 5, 8, 6],
    "registered_new": [0, 2, 2, 1, 3],
}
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
    "memory_slots": 2000,
    "seed": SEED,
    "chunk": 32,
    "joint_step": True,
    "probe": True,
    "align": False,
    "bisect": False,
    "orthogonal": True,
    "stable_k": False,
    "peak_curve": True,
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


def _oom(exc: BaseException) -> bool:
    return "out of memory" in str(exc).lower()


def _sessions(x: np.ndarray, y: np.ndarray) -> list[dict]:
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
    return sessions


def _band(class_id: str) -> str:
    index = int(class_id)
    if 0 <= index < len(BANDS):
        return BANDS[index]
    return str(class_id)


def render_report(result: dict) -> str:
    sessions = result["sessions"]
    accuracies = [float(row["score"]["accuracy"]) for row in sessions]
    lines = [
        "# 振动锋曲线",
        "",
        "种子 2026 的混合划分，旋钮与 `sil0p10_d10_m8_kmax_r5` 相同，另外把 512 维锋曲线接到 320 维后面。",
        "对照是同一划分、同一旋钮、没有锋曲线的振动结果。",
        "",
        "| 会话 | 没有曲线 | 锋曲线 | 类数 | 登记的新类 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for index, row in enumerate(sessions):
        registered = int(row["registered_new"])
        chosen = "" if row["k"] is None else str(int(row["k"]))
        lines.append(
            f"| {index} | {BASELINE['accuracy'][index]:.4f} | {accuracies[index]:.4f} | "
            f"{BASELINE['k'][index] if BASELINE['k'][index] is not None else ''} → {chosen} | "
            f"{BASELINE['registered_new'][index]} → {registered} |"
        )
    lines.append(f"| 平均 | {BASELINE['mean']:.4f} | {float(result['mean_accuracy']):.4f} |  |  |")
    lines.extend(["", "## 后四段每一团里的真实频段", ""])
    for row in sessions[1:]:
        lines.append(f"### 会话 {row['session']}")
        lines.append("")
        groups = row.get("cluster_bands") or []
        if not groups:
            lines.append("这一段没有团的计数。")
            lines.append("")
            continue
        lines.append("| 团 | 窗口数 | 频段 |")
        lines.append("| ---: | ---: | --- |")
        for group in groups:
            parts = [
                f"{_band(class_id)} {count}"
                for class_id, count in sorted(group["classes"].items(), key=lambda item: -item[1])
            ]
            lines.append(f"| {group['cluster']} | {group['count']} | {', '.join(parts)} |")
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    if SEED != 2026:
        raise RuntimeError(f"split seed 是 {SEED}")
    if OUT.is_file():
        print("skip finished Vibration", flush=True)
        return
    x, y = load_dataset("Vibration")
    if tuple(x.shape[1:]) != (1, 1024):
        raise RuntimeError(f"Vibration 形状是 {tuple(x.shape[1:])}")
    sessions = _sessions(x, y)
    for index, session in enumerate(sessions):
        print(
            f"Vibration s{index} classes={session['classes']} "
            f"train={len(session['train_y'])} test={len(session['test_y'])}",
            flush=True,
        )
    batch = 128
    result = None
    while True:
        cfg = dict(KNOBS)
        cfg.update(
            {
                "dataset": "Vibration",
                "version": "v15-peak",
                "sessions": sessions,
                "m_max": 8,
                "batch_size": batch,
                "seed": SEED,
            }
        )
        print(
            f"Vibration peak batch {batch} m_max {cfg['m_max']} sil {cfg['sil_floor']} depth {cfg['depth']}",
            flush=True,
        )
        try:
            torch.manual_seed(SEED)
            result, _state = run_lifelong(cfg, None)
            result["batch_size"] = batch
            break
        except RuntimeError as exc:
            if not _oom(exc) or batch <= 2:
                raise
            print(f"Vibration peak OOM at batch {batch}", flush=True)
            batch //= 2
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    result.update({"split": "mix2026", "seed": SEED, "peak_curve": True, "sil_floor": 0.1, "depth": 10})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUT.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(_plain(result), ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(OUT)
    accuracies = [row["score"]["accuracy"] for row in result["sessions"]]
    print(
        "ready Vibration " + " ".join(f"{value:.4f}" for value in accuracies) + f" avg {result['mean_accuracy']:.4f}",
        flush=True,
    )
    print("training finished", flush=True)


if __name__ == "__main__":
    main()
