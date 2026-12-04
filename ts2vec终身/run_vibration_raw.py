"""Vibration only. Clustering uses the raw window and nothing derived from it.

The cosine head still reads the joined 832-d vector, matching the peak-curve runs.
Knobs and the seed-2026 mixed split stay the same.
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
from run_vibration_peak import BANDS, KNOBS, _oom, _plain, _sessions  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "runs" / "v15_mix2026_raw" / "Vibration.json"
ROWS = [
    ("没有曲线", [0.9800, 0.5456, 0.5058, 0.4559, 0.4570], 0.5889, [None, 5, 5, 8, 6], [0, 2, 2, 1, 3]),
    ("拼接后聚类", [0.9888, 0.6613, 0.6967, 0.6841, 0.6657], 0.7393, [None, 8, 8, 8, 8], [0, 4, 4, 3, 5]),
    ("只按锋曲线", [0.9900, 0.6781, 0.6987, 0.7581, 0.7455], 0.7741, [None, 7, 7, 8, 6], [0, 2, 6, 4, 3]),
]


def _band(class_id: str) -> str:
    index = int(class_id)
    if 0 <= index < len(BANDS):
        return BANDS[index]
    return str(class_id)


def _cell(value) -> str:
    return "" if value is None else str(value)


def render_report(result: dict) -> str:
    sessions = result["sessions"]
    accuracies = [float(row["score"]["accuracy"]) for row in sessions]
    lines = [
        "# 振动原窗口聚类",
        "",
        "种子 2026 的混合划分，旋钮与 `sil0p10_d10_m8_kmax_r5` 相同。",
        "聚类只看原始窗口的 1024 个采样点。余弦头仍读拼接后的 832 维。",
        "",
        "| 会话 | 没有曲线 | 拼接后聚类 | 只按锋曲线 | 原窗口 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for index, _row in enumerate(sessions):
        lines.append(
            "| {session} | {base:.4f} | {joined:.4f} | {curve:.4f} | {raw:.4f} |".format(
                session=index,
                base=ROWS[0][1][index],
                joined=ROWS[1][1][index],
                curve=ROWS[2][1][index],
                raw=accuracies[index],
            )
        )
    lines.append(
        "| 平均 | {base:.4f} | {joined:.4f} | {curve:.4f} | {raw:.4f} |".format(
            base=ROWS[0][2], joined=ROWS[1][2], curve=ROWS[2][2], raw=float(result["mean_accuracy"]),
        )
    )
    lines.extend(["", "| 会话 | 类数 | 登记的新类 |", "| --- | --- | --- |"])
    for index, row in enumerate(sessions):
        chosen = "" if row["k"] is None else str(int(row["k"]))
        lines.append(
            f"| {index} | {_cell(ROWS[0][3][index])} / {_cell(ROWS[1][3][index])} / {_cell(ROWS[2][3][index])} / {chosen} | "
            f"{ROWS[0][4][index]} / {ROWS[1][4][index]} / {ROWS[2][4][index]} / {int(row['registered_new'])} |"
        )
    lines.extend(["", "类数和登记的新类按没有曲线、拼接、锋曲线、原窗口排列。", "", "## 后四段每一团里的真实频段", ""])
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
                "version": "v15-raw",
                "sessions": sessions,
                "m_max": 8,
                "batch_size": batch,
                "seed": SEED,
                "peak_curve": True,
                "cluster_raw": True,
            }
        )
        print(
            f"Vibration raw batch {batch} m_max {cfg['m_max']} sil {cfg['sil_floor']} depth {cfg['depth']}",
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
            print(f"Vibration raw OOM at batch {batch}", flush=True)
            batch //= 2
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    result.update(
        {
            "split": "mix2026",
            "seed": SEED,
            "peak_curve": True,
            "cluster_raw": True,
            "sil_floor": 0.1,
            "depth": 10,
        }
    )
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
