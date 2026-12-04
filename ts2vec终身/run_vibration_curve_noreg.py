"""Train on the peak curve without clustering a new class into the cosine head.

Session 0 still learns its labeled classes. Later sessions only replay those
classes. The head does not gain rows, and no arrival window is given a new label.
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

from loop import run_lifelong  # noqa: E402
from datautil import load_dataset  # noqa: E402
from mix20_baselines.split_mix import SEED  # noqa: E402
from run_vibration_curve_train import KNOBS, _curve_nct, _plain, _sessions  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "runs" / "v15_mix2026_curve_noreg" / "Vibration.json"
REPORT = HERE / "结果_v15_mix2026_curve_noreg.md"
CURVE = [0.9187, 0.4713, 0.5029, 0.5494, 0.4980]
CURVE_MEAN = 0.5881


def render_report(result: dict) -> str:
    sessions = result["sessions"]
    accuracies = [float(row["score"]["accuracy"]) for row in sessions]
    lines = [
        "# 振动锋曲线训练，不登记新类",
        "",
        "种子 2026 的混合划分。原窗口不进入训练，输入是 512 维锋曲线。",
        "后四段不做轮廓聚类，余弦头不加新行，只重放会话 0 的类。",
        "",
        "| 会话 | 锋曲线训练并聚类登记 | 去掉聚类注册 |",
        "| --- | ---: | ---: |",
    ]
    for index, row in enumerate(sessions):
        lines.append(
            f"| {index} | {CURVE[index]:.4f} | {accuracies[index]:.4f} |"
        )
        if int(row["registered_new"]) != 0:
            raise RuntimeError(f"会话 {index} 仍登记了 {row['registered_new']} 个新类")
    lines.append(f"| 平均 | {CURVE_MEAN:.4f} | {float(result['mean_accuracy']):.4f} |")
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
    batch = 128
    result = None
    while True:
        cfg = dict(KNOBS)
        cfg.update(
            {
                "dataset": "Vibration",
                "version": "v15-curve-noreg",
                "sessions": sessions,
                "batch_size": batch,
                "seed": SEED,
                "cluster_register": False,
                "report_bands": False,
            }
        )
        print(f"Vibration curve-noreg batch {batch}", flush=True)
        try:
            torch.manual_seed(SEED)
            result, _state = run_lifelong(cfg, None)
            result["batch_size"] = batch
            break
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower() or batch <= 2:
                raise
            print(f"Vibration curve-noreg OOM at batch {batch}", flush=True)
            batch //= 2
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    result.update(
        {
            "split": "mix2026",
            "seed": SEED,
            "train_on": "peak_curve",
            "cluster_register": False,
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
