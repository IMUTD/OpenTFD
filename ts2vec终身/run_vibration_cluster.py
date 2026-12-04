"""Open-world vibration task using only peak-curve cluster centers.

Each session clusters its arrival curves. Every cluster center is a class.
Test windows take the nearest center, and accuracy is the Hungarian match
between those centers and the true bands. No TS2Vec encoder and no cosine head.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cluster_bench"))
sys.path.insert(0, str(ROOT / "opentfd"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from datautil import load_dataset  # noqa: E402
from loop import _cluster_bands, partition, peak_curve, to_ntc  # noqa: E402
from metrics import tgcd_accuracies  # noqa: E402
from mix20_baselines.split_mix import SEED  # noqa: E402
from run_vibration_peak import BANDS, _plain, _sessions  # noqa: E402
from score import hungarian_accuracy  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "runs" / "v15_mix2026_cluster" / "Vibration.json"
REPORT = HERE / "结果_v15_mix2026_cluster.md"
PRIOR = [
    ("没有曲线", [0.9800, 0.5456, 0.5058, 0.4559, 0.4570], 0.5889),
    ("拼接后聚类", [0.9888, 0.6613, 0.6967, 0.6841, 0.6657], 0.7393),
    ("锋曲线再经余弦头", [0.9900, 0.6781, 0.6987, 0.7581, 0.7455], 0.7741),
    ("原窗口", [0.9888, 0.7231, 0.5492, 0.5856, 0.5002], 0.6694),
]


def _band(class_id: str) -> str:
    index = int(class_id)
    if 0 <= index < len(BANDS):
        return BANDS[index]
    return str(class_id)


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return vector / max(norm, 1e-6)


def _nearest(curves: np.ndarray, ids: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    dots = np.asarray(curves, dtype=np.float32) @ vectors.T
    return ids[np.argmax(dots, axis=1)]


def render_report(result: dict) -> str:
    sessions = result["sessions"]
    accuracies = [float(row["score"]["accuracy"]) for row in sessions]
    header = "| 会话 | " + " | ".join(name for name, _values, _mean in PRIOR) + " | 只聚类 |"
    align = "| --- | " + " | ".join("---:" for _item in PRIOR) + " | ---: |"
    lines = [
        "# 振动锋曲线直接聚类",
        "",
        "种子 2026 的混合划分。不训练 TS2Vec，也不使用余弦头。",
        "每条窗口是 512 维锋曲线。每一段都做轮廓聚类，团中心就是一类。",
        "测试窗口归最近的中心，准确率是这些中心和真实频段的匈牙利匹配。",
        "",
        header,
        align,
    ]
    for index, _row in enumerate(sessions):
        cells = " | ".join(f"{values[index]:.4f}" for _name, values, _mean in PRIOR)
        lines.append(f"| {index} | {cells} | {accuracies[index]:.4f} |")
    means = " | ".join(f"{mean:.4f}" for _name, _values, mean in PRIOR)
    lines.append(f"| 平均 | {means} | {float(result['mean_accuracy']):.4f} |")
    lines.extend(["", "| 会话 | 类数 | 中心数 | 轮廓系数 | 到达包匈牙利 |", "| --- | ---: | ---: | ---: | ---: |"])
    for row in sessions:
        chosen = "" if row["k"] is None else str(int(row["k"]))
        silhouette = "" if row["silhouette"] is None else f"{float(row['silhouette']):.4f}"
        lines.append(
            f"| {row['session']} | {chosen} | {int(row['registered_new'])} | {silhouette} | {float(row['packet_hungarian']):.4f} |"
        )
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
    x, y = load_dataset("Vibration")
    if tuple(x.shape[1:]) != (1, 1024):
        raise RuntimeError(f"Vibration 形状是 {tuple(x.shape[1:])}")
    sessions = _sessions(x, y)
    ids: list[int] = []
    vectors: list[np.ndarray] = []
    seen: list[int] = []
    next_id = 0
    rows = []
    for index, session in enumerate(sessions):
        train_curve = peak_curve(to_ntc(session["train_x"]))
        test_curve = peak_curve(to_ntc(session["test_x"]))
        train_y = np.asarray(session["train_y"], dtype=np.int64)
        test_y = np.asarray(session["test_y"], dtype=np.int64)
        classes = [int(value) for value in session["classes"]]
        print(
            f"Vibration s{index} classes={classes} train={len(train_y)} test={len(test_y)}",
            flush=True,
        )
        found = partition(train_curve, 8, SEED + index, 0.1, "max")
        labels = np.asarray(found["labels"], dtype=np.int64)
        added = 0
        for cluster in sorted(set(int(value) for value in labels.tolist())):
            chosen = train_curve[labels == cluster]
            ids.append(next_id)
            vectors.append(_unit(chosen.mean(axis=0)).astype(np.float32))
            next_id += 1
            added += 1
        center_ids = np.asarray(ids, dtype=np.int64)
        center_vectors = np.stack(vectors)
        test_pred = _nearest(test_curve, center_ids, center_vectors)
        known = np.asarray(seen, dtype=np.int64)
        matched = tgcd_accuracies(test_y, test_pred, known)
        accuracy = float(hungarian_accuracy(test_y, test_pred))
        packet = float(hungarian_accuracy(train_y, labels))
        score = {
            "accuracy": accuracy,
            "known_accuracy": matched["eta_k"],
            "new_accuracy": matched["eta_uk"],
            "n_test": int(len(test_y)),
        }
        print(
            f"session {index} k {found['k']} silhouette {found['silhouette']} centers {added} acc {accuracy:.4f}",
            flush=True,
        )
        row = {
            "session": index,
            "classes": classes,
            "score": score,
            "registered_new": added,
            "k": None if found["k"] in (None, 0) else int(found["k"]),
            "silhouette": found["silhouette"],
            "scores": found.get("scores") or {},
            "max_cluster": int(np.bincount(labels).max()) if len(labels) else 0,
            "packet_hungarian": packet,
        }
        if index > 0:
            row["cluster_bands"] = _cluster_bands(labels, train_y)
        rows.append(row)
        seen.extend(classes)
    accuracies = [row["score"]["accuracy"] for row in rows]
    result = {
        "dataset": "Vibration",
        "version": "v15-cluster-hungarian",
        "split": "mix2026",
        "seed": SEED,
        "peak_curve": True,
        "cluster_only": True,
        "hungarian": True,
        "sil_floor": 0.1,
        "m_max": 8,
        "sessions": rows,
        "mean_accuracy": float(np.mean(accuracies)),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUT.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(_plain(result), ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(OUT)
    REPORT.write_text(render_report(result), encoding="utf-8")
    print(
        "ready Vibration " + " ".join(f"{value:.4f}" for value in accuracies) + f" avg {result['mean_accuracy']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
