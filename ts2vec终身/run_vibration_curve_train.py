"""Train TS2Vec on the peak curve, and register classes from the encoded vectors.

The raw 1024-point window never enters contrastive training or the cosine head.
Each window is replaced by its 512-d peak curve, shaped as a length-512 series.
Clustering for new classes uses the 320-d encoder output.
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
from loop import peak_curve, run_lifelong, to_ntc  # noqa: E402
from mix20_baselines.split_mix import SEED, assert_split, build_indices  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "runs" / "v15_mix2026_curve_train" / "Vibration.json"
REPORT = HERE / "结果_v15_mix2026_curve_train.md"
BANDS = [
    "0-5hz", "5-5hz", "5-10hz", "10-10hz", "10-15hz", "15-15hz", "15-20hz", "20-20hz",
    "20-25hz", "25-25hz", "25-30hz", "30-30hz", "30-35hz", "35-35hz", "35-40hz", "40-40hz",
    "40-45hz", "45-45hz", "45-50hz", "50-50hz",
]
PRIOR = [
    ("没有曲线", [0.9800, 0.5456, 0.5058, 0.4559, 0.4570], 0.5889),
    ("拼接后聚类", [0.9888, 0.6613, 0.6967, 0.6841, 0.6657], 0.7393),
    ("锋曲线再经余弦头", [0.9900, 0.6781, 0.6987, 0.7581, 0.7455], 0.7741),
    ("原窗口", [0.9888, 0.7231, 0.5492, 0.5856, 0.5002], 0.6694),
    ("锋曲线匈牙利", [0.8300, 0.6694, 0.7100, 0.7369, 0.7450], 0.7383),
]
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
    "probe": False,
    "align": False,
    "bisect": False,
    "orthogonal": True,
    "stable_k": False,
    "peak_curve": False,
    "report_bands": True,
    "m_max": 8,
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


def _curve_nct(x_nct: np.ndarray) -> np.ndarray:
    curve = peak_curve(to_ntc(x_nct))
    if curve.ndim != 2 or curve.shape[1] != 512:
        raise RuntimeError(f"锋曲线形状是 {curve.shape}")
    return curve[:, None, :].astype(np.float32)


def _band(class_id: str) -> str:
    index = int(class_id)
    if 0 <= index < len(BANDS):
        return BANDS[index]
    return str(class_id)


def render_report(result: dict) -> str:
    sessions = result["sessions"]
    accuracies = [float(row["score"]["accuracy"]) for row in sessions]
    header = "| 会话 | " + " | ".join(name for name, _values, _mean in PRIOR) + " | 锋曲线训练 |"
    align = "| --- | " + " | ".join("---:" for _item in PRIOR) + " | ---: |"
    lines = [
        "# 振动锋曲线训练",
        "",
        "种子 2026 的混合划分。原窗口不进入训练。",
        "每条窗口换成 512 维锋曲线，TS2Vec 在这条曲线上做对比学习。",
        "新类用编码后的 320 维向量做轮廓聚类再登记。",
        "",
        header,
        align,
    ]
    for index, _row in enumerate(sessions):
        cells = " | ".join(f"{values[index]:.4f}" for _name, values, _mean in PRIOR)
        lines.append(f"| {index} | {cells} | {accuracies[index]:.4f} |")
    means = " | ".join(f"{mean:.4f}" for _name, _values, mean in PRIOR)
    lines.append(f"| 平均 | {means} | {float(result['mean_accuracy']):.4f} |")
    lines.extend(["", "| 会话 | 类数 | 登记的新类 | 轮廓系数 |", "| --- | ---: | ---: | ---: |"])
    for row in sessions:
        chosen = "" if row["k"] is None else str(int(row["k"]))
        silhouette = "" if row["silhouette"] is None else f"{float(row['silhouette']):.4f}"
        lines.append(f"| {row['session']} | {chosen} | {int(row['registered_new'])} | {silhouette} |")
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
    for session in sessions:
        session["train_x"] = _curve_nct(session["train_x"])
        session["test_x"] = _curve_nct(session["test_x"])
    for index, session in enumerate(sessions):
        print(
            f"Vibration s{index} classes={session['classes']} "
            f"train={session['train_x'].shape} test={session['test_x'].shape}",
            flush=True,
        )
    batch = 128
    result = None
    while True:
        cfg = dict(KNOBS)
        cfg.update(
            {
                "dataset": "Vibration",
                "version": "v15-curve-train",
                "sessions": sessions,
                "batch_size": batch,
                "seed": SEED,
            }
        )
        print(f"Vibration curve-train batch {batch}", flush=True)
        try:
            torch.manual_seed(SEED)
            result, _state = run_lifelong(cfg, None)
            result["batch_size"] = batch
            break
        except RuntimeError as exc:
            if not _oom(exc) or batch <= 2:
                raise
            print(f"Vibration curve-train OOM at batch {batch}", flush=True)
            batch //= 2
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    result.update(
        {
            "split": "mix2026",
            "seed": SEED,
            "train_on": "peak_curve",
            "register_on": "encoded",
            "peak_curve": False,
            "sil_floor": 0.1,
            "depth": 10,
        }
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUT.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(_plain(result), ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(OUT)
    REPORT.write_text(render_report(result), encoding="utf-8")
    accuracies = [row["score"]["accuracy"] for row in result["sessions"]]
    print(
        "ready Vibration " + " ".join(f"{value:.4f}" for value in accuracies) + f" avg {result['mean_accuracy']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
