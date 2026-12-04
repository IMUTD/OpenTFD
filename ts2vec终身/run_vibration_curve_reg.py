"""Random new rows. The peak curve is used only to register classes.

The cosine head reads the 320-d encoder vector. Memory holds 100 windows.
"""

from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cluster_bench"))
sys.path.insert(0, str(ROOT / "opentfd"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from datautil import load_dataset  # noqa: E402
from loop import run_lifelong  # noqa: E402
from mix20_baselines.split_mix import SEED  # noqa: E402
from run_vibration_peak import BANDS, KNOBS, _plain, _sessions  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "runs" / "v15_mix2026_reg100_curve_reg" / "Vibration.json"
REPORT = HERE / "结果_v15_mix2026_reg100_curve_reg.md"
JOINED = [0.9900, 0.6188, 0.6833, 0.6806, 0.6222]
JOINED_MEAN = 0.7190
JOINED_NEW = [0, 6, 6, 4, 3]


def _band(class_id: str) -> str:
    index = int(class_id)
    if 0 <= index < len(BANDS):
        return BANDS[index]
    return str(class_id)


def render_report(result: dict) -> str:
    sessions = result["sessions"]
    accuracies = [float(row["score"]["accuracy"]) for row in sessions]
    lines = [
        "# 锋曲线只用于注册",
        "",
        "种子 2026，记忆总量 100。新行随机初始化。",
        "余弦头只读 320 维编码。锋曲线只在后四段聚类时使用。",
        "",
        "| 会话 | 锋曲线拼进向量 | 只用于注册 | 登记 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for index, row in enumerate(sessions):
        lines.append(
            f"| {index} | {JOINED[index]:.4f} | {accuracies[index]:.4f} | "
            f"{JOINED_NEW[index]} → {int(row['registered_new'])} |"
        )
    lines.append(f"| 平均 | {JOINED_MEAN:.4f} | {float(result['mean_accuracy']):.4f} |  |")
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
    batch = 128
    result = None
    while True:
        cfg = dict(KNOBS)
        cfg.update(
            {
                "dataset": "Vibration",
                "version": "v15-reg100-curve-reg",
                "sessions": sessions,
                "m_max": 8,
                "batch_size": batch,
                "seed": SEED,
                "memory_slots": 100,
                "peak_curve": False,
                "cluster_peak_only": True,
                "report_bands": True,
                "occupy_mode": "label",
                "head_init": "random",
                "orthogonal": True,
                "k_rule": "max",
            }
        )
        print(f"curve-reg batch {batch} memory 100", flush=True)
        try:
            torch.manual_seed(SEED)
            result, _state = run_lifelong(cfg, None)
            result["batch_size"] = batch
            break
        except RuntimeError as exc:
            text = str(exc).lower()
            if ("out of memory" not in text and "memory allocation" not in text) or batch <= 2:
                raise
            print(f"curve-reg OOM at batch {batch}", flush=True)
            batch //= 2
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    result.update(
        {
            "split": "mix2026",
            "seed": SEED,
            "memory_slots": 100,
            "peak_curve": False,
            "cluster_peak_only": True,
        }
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUT.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(_plain(result), ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(OUT)
    REPORT.write_text(render_report(result), encoding="utf-8")
    accuracies = [row["score"]["accuracy"] for row in result["sessions"]]
    print(
        "ready curve-reg " + " ".join(f"{value:.4f}" for value in accuracies) + f" avg {result['mean_accuracy']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
