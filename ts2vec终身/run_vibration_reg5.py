"""Five peak-curve registration variants. Memory holds 100 windows in total."""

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
from mix20_baselines.split_mix import SEED  # noqa: E402
from run_vibration_peak import BANDS, KNOBS, _oom, _plain, _sessions  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "runs" / "v15_mix2026_reg100"
REPORT = HERE / "结果_v15_mix2026_reg100.md"
VERSIONS = [
    {
        "name": "v1",
        "title": "随机新行",
        "k_rule": "max",
        "bisect": False,
        "tight_clusters": False,
        "occupy_mode": "label",
        "orthogonal": True,
        "curve_scale": 1.0,
    },
    {
        "name": "v2",
        "title": "832维中心",
        "k_rule": "max",
        "bisect": False,
        "tight_clusters": False,
        "occupy_mode": "center",
        "orthogonal": True,
        "curve_scale": 1.0,
    },
    {
        "name": "v3",
        "title": "关掉正交",
        "k_rule": "max",
        "bisect": False,
        "tight_clusters": False,
        "occupy_mode": "center",
        "orthogonal": False,
        "curve_scale": 1.0,
    },
    {
        "name": "v4",
        "title": "少切并筛紧团",
        "k_rule": "min_margin",
        "bisect": True,
        "tight_clusters": True,
        "occupy_mode": "center",
        "orthogonal": True,
        "curve_scale": 1.0,
    },
    {
        "name": "v5",
        "title": "锋曲线乘2",
        "k_rule": "min_margin",
        "bisect": True,
        "tight_clusters": True,
        "occupy_mode": "center",
        "orthogonal": True,
        "curve_scale": 2.0,
    },
]


def _band(class_id: str) -> str:
    index = int(class_id)
    if 0 <= index < len(BANDS):
        return BANDS[index]
    return str(class_id)


def _run_one(sessions: list[dict], spec: dict) -> dict:
    out = OUT_DIR / spec["name"] / "Vibration.json"
    if out.is_file():
        print(f"skip finished {spec['name']}", flush=True)
        return json.loads(out.read_text(encoding="utf-8"))
    batch = 128
    result = None
    while True:
        cfg = dict(KNOBS)
        cfg.update(
            {
                "dataset": "Vibration",
                "version": f"v15-reg100-{spec['name']}",
                "sessions": sessions,
                "m_max": 8,
                "batch_size": batch,
                "seed": SEED,
                "memory_slots": 100,
                "peak_curve": True,
                "cluster_peak_only": True,
                "report_bands": True,
                "k_rule": spec["k_rule"],
                "bisect": spec["bisect"],
                "tight_clusters": spec["tight_clusters"],
                "occupy_mode": spec["occupy_mode"],
                "orthogonal": spec["orthogonal"],
                "curve_scale": spec["curve_scale"],
                "head_init": "random",
            }
        )
        print(f"{spec['name']} batch {batch} memory 100", flush=True)
        try:
            torch.manual_seed(SEED)
            result, _state = run_lifelong(cfg, None)
            result["batch_size"] = batch
            break
        except RuntimeError as exc:
            text = str(exc).lower()
            retry = "out of memory" in text or "memory allocation" in text
            if not retry or batch <= 2:
                raise
            print(f"{spec['name']} OOM at batch {batch}", flush=True)
            batch //= 2
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    result.update(
        {
            "split": "mix2026",
            "seed": SEED,
            "memory_slots": 100,
            "spec": spec["name"],
            "title": spec["title"],
            "k_rule": spec["k_rule"],
            "bisect": spec["bisect"],
            "tight_clusters": spec["tight_clusters"],
            "occupy_mode": spec["occupy_mode"],
            "orthogonal": spec["orthogonal"],
            "curve_scale": spec["curve_scale"],
        }
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(_plain(result), ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(out)
    accuracies = [row["score"]["accuracy"] for row in result["sessions"]]
    print(
        f"ready {spec['name']} " + " ".join(f"{value:.4f}" for value in accuracies) + f" avg {result['mean_accuracy']:.4f}",
        flush=True,
    )
    return result


def render_report(results: list[dict]) -> str:
    lines = [
        "# 锋曲线注册五版，记忆 100",
        "",
        "种子 2026 的混合划分。记忆总量 100 条，所有类合用。",
        "聚类看 512 维锋曲线。版本五只在余弦头里把锋曲线乘 2。",
        "",
        "| 会话 | " + " | ".join(item["title"] for item in results) + " |",
        "| --- | " + " | ".join("---:" for _item in results) + " |",
    ]
    counts = len(results[0]["sessions"])
    for index in range(counts):
        cells = " | ".join(f"{float(item['sessions'][index]['score']['accuracy']):.4f}" for item in results)
        lines.append(f"| {index} | {cells} |")
    means = " | ".join(f"{float(item['mean_accuracy']):.4f}" for item in results)
    lines.append(f"| 平均 | {means} |")
    lines.extend(["", "| 会话 | " + " | ".join(f"{item['title']}登记" for item in results) + " |", "| --- | " + " | ".join("---:" for _item in results) + " |"])
    for index in range(counts):
        cells = " | ".join(str(int(item["sessions"][index]["registered_new"])) for item in results)
        lines.append(f"| {index} | {cells} |")
    for item in results:
        lines.extend(["", f"## {item['title']}", ""])
        for row in item["sessions"][1:]:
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
                    for class_id, count in sorted(group["classes"].items(), key=lambda pair: -pair[1])
                ]
                lines.append(f"| {group['cluster']} | {group['count']} | {', '.join(parts)} |")
            lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    if SEED != 2026:
        raise RuntimeError(f"split seed 是 {SEED}")
    x, y = load_dataset("Vibration")
    if tuple(x.shape[1:]) != (1, 1024):
        raise RuntimeError(f"Vibration 形状是 {tuple(x.shape[1:])}")
    sessions = _sessions(x, y)
    results = [_run_one(sessions, spec) for spec in VERSIONS]
    REPORT.write_text(render_report(results), encoding="utf-8")
    print("five versions written", flush=True)


if __name__ == "__main__":
    main()
