"""Increase replay memory by 50 until mean accuracy stops rising.

The setup matches the memory-100 random-new-row run: the peak curve is
concatenated for the cosine head and is also the clustering feature.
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
from run_vibration_peak import KNOBS, _plain, _sessions  # noqa: E402

HERE = Path(__file__).resolve().parent
BASE = HERE / "runs" / "v15_mix2026_reg100" / "v1" / "Vibration.json"
OUT_DIR = HERE / "runs" / "v15_mix2026_mem_sweep"
REPORT = HERE / "结果_v15_mix2026_mem_sweep.md"
START = 150
STEP = 50
MIN_GAIN = 0.01


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _accuracies(result: dict) -> list[float]:
    return [float(row["score"]["accuracy"]) for row in result["sessions"]]


def _registered(result: dict) -> list[int]:
    return [int(row["registered_new"]) for row in result["sessions"]]


def render_report(rows: list[tuple[int, dict]]) -> str:
    lines = [
        "# 记忆量每次加 50",
        "",
        "种子 2026 的振动混合划分。随机新行，锋曲线拼进 320 维向量，聚类也用锋曲线。",
        "某一档的五段平均比上一档提高不足 0.01，或比上一档更低，就停止。",
        "",
        "| 记忆 | 会话0 | 会话1 | 会话2 | 会话3 | 会话4 | 平均 | 登记 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for slots, result in rows:
        values = _accuracies(result)
        registered = "/".join(str(item) for item in _registered(result))
        cells = " | ".join(f"{value:.4f}" for value in values)
        lines.append(f"| {slots} | {cells} | {float(result['mean_accuracy']):.4f} | {registered} |")
    lines.append("")
    return "\n".join(lines) + "\n"


def _run_one(sessions: list[dict], slots: int) -> dict:
    out = OUT_DIR / f"m{slots}" / "Vibration.json"
    if out.is_file():
        print(f"skip finished memory {slots}", flush=True)
        return _load(out)
    batch = 128
    result = None
    while True:
        cfg = dict(KNOBS)
        cfg.update(
            {
                "dataset": "Vibration",
                "version": f"v15-mem-{slots}",
                "sessions": sessions,
                "m_max": 8,
                "batch_size": batch,
                "seed": SEED,
                "memory_slots": slots,
                "peak_curve": True,
                "cluster_peak_only": True,
                "report_bands": True,
                "k_rule": "max",
                "bisect": False,
                "tight_clusters": False,
                "occupy_mode": "label",
                "orthogonal": True,
                "curve_scale": 1.0,
                "head_init": "random",
            }
        )
        print(f"memory {slots} batch {batch}", flush=True)
        try:
            torch.manual_seed(SEED)
            result, _state = run_lifelong(cfg, None)
            result["batch_size"] = batch
            break
        except RuntimeError as exc:
            text = str(exc).lower()
            if ("out of memory" not in text and "memory allocation" not in text) or batch <= 2:
                raise
            print(f"memory {slots} OOM at batch {batch}", flush=True)
            batch //= 2
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    result.update({"split": "mix2026", "seed": SEED, "memory_slots": slots, "peak_curve": True, "cluster_peak_only": True})
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(_plain(result), ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(out)
    print(
        f"ready memory {slots} " + " ".join(f"{value:.4f}" for value in _accuracies(result))
        + f" avg {float(result['mean_accuracy']):.4f}",
        flush=True,
    )
    return result


def main() -> None:
    if SEED != 2026:
        raise RuntimeError(f"split seed 是 {SEED}")
    if not BASE.is_file():
        raise RuntimeError(f"缺少记忆 100 的结果 {BASE}")
    base = _load(BASE)
    previous = float(base["mean_accuracy"])
    kept: list[tuple[int, dict]] = [(100, base)]
    x, y = load_dataset("Vibration")
    if tuple(x.shape[1:]) != (1, 1024):
        raise RuntimeError(f"Vibration 形状是 {tuple(x.shape[1:])}")
    sessions = _sessions(x, y)
    slots = START
    while True:
        result = _run_one(sessions, slots)
        current = float(result["mean_accuracy"])
        kept.append((slots, result))
        REPORT.write_text(render_report(kept), encoding="utf-8")
        gain = current - previous
        print(f"memory {slots} gain {gain:.4f}", flush=True)
        if gain < MIN_GAIN:
            print(f"stop at memory {slots}", flush=True)
            break
        previous = current
        slots += STEP
    print("sweep written", flush=True)


if __name__ == "__main__":
    main()
