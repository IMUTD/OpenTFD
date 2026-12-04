"""Train memory 200 through 500 in steps of 50. The 100 and 150 runs stay."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_vibration_memory_sweep import (  # noqa: E402
    BASE,
    OUT_DIR,
    REPORT,
    _accuracies,
    _load,
    _registered,
    _run_one,
    _sessions,
)
from datautil import load_dataset  # noqa: E402
from mix20_baselines.split_mix import SEED  # noqa: E402

SLOTS = list(range(200, 501, 50))


def render(rows: list[tuple[int, dict]]) -> str:
    lines = [
        "# 记忆量从 200 到 500",
        "",
        "种子 2026 的振动混合划分。随机新行，锋曲线拼进 320 维向量，聚类也用锋曲线。",
        "记忆 100 和 150 是已有结果。这一次把 200、250、300、350、400、450、500 都跑完。",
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


def main() -> None:
    if SEED != 2026:
        raise RuntimeError(f"split seed 是 {SEED}")
    rows = [(100, _load(BASE))]
    earlier = OUT_DIR / "m150" / "Vibration.json"
    if earlier.is_file():
        rows.append((150, _load(earlier)))
    x, y = load_dataset("Vibration")
    if tuple(x.shape[1:]) != (1, 1024):
        raise RuntimeError(f"Vibration 形状是 {tuple(x.shape[1:])}")
    sessions = _sessions(x, y)
    for slots in SLOTS:
        result = _run_one(sessions, slots)
        rows.append((slots, result))
        REPORT.write_text(render(rows), encoding="utf-8")
        print(
            f"kept memory {slots} avg {float(result['mean_accuracy']):.4f}",
            flush=True,
        )
    print("range written", flush=True)


if __name__ == "__main__":
    main()
