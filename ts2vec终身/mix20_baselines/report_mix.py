"""Score saved predictions. This file does not train."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import sys

TASK = Path(__file__).resolve().parents[2].parent / "sysbaseline" / "task-sys"
if str(TASK) not in sys.path:
    sys.path.insert(0, str(TASK))

from task_sys.metrics import accuracy, align_predictions, arrive_leak, per_class_stats

METHODS = ["promptccd", "igcd", "ncddlt", "opengcd"]
METHOD_NAMES = {
    "promptccd": "PromptCCD",
    "igcd": "IGCD-u",
    "ncddlt": "NCD-DLT",
    "opengcd": "OpenGCD",
}
DATASETS = [
    "Fungi",
    "GestureMidAirD1",
    "SwedishLeaf",
    "CharacterTrajectories",
    "DSA",
    "Vibration",
]


def _fmt(value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return f"{float(value):.4f}"


def _load_sessions(folder: Path, meta: dict) -> list[dict]:
    oracle = set(meta["packets"][0]["classes"])
    locked: dict[int, int] = {}
    rows = []
    for session in range(5):
        path = folder / f"s{session}.npz"
        if not path.exists():
            break
        blob = np.load(path)
        test_y = blob["test_y"].astype(np.int64)
        pred_raw = blob["pred_raw"].astype(np.int64)
        before = dict(locked)
        aligned, locked = align_predictions(test_y, pred_raw, oracle, locked)
        classes_now = [int(c) for packet in meta["packets"][: session + 1] for c in packet["classes"]]
        new_classes = [int(c) for c in meta["packets"][session]["classes"]]
        old_classes = [int(c) for packet in meta["packets"][:session] for c in packet["classes"]]
        matched = set(locked.values()) - set(before.values()) - oracle
        if session == 0:
            matched_new = None
        else:
            matched_new = len(matched & set(new_classes)) / max(len(new_classes), 1)
        old_pred = set(oracle) | set(before)
        old_mask = np.isin(test_y, old_classes) if old_classes else np.zeros(len(test_y), dtype=bool)
        false_new = None
        if old_mask.any():
            false_new = float(np.mean([int(pred_raw[i]) not in old_pred for i in np.flatnonzero(old_mask)]))
        arrival_y = blob["arrival_y"].astype(np.int64) if "arrival_y" in blob else np.zeros((0,), dtype=np.int64)
        arrival_raw = blob["arrival_pred"].astype(np.int64) if "arrival_pred" in blob else np.zeros((0,), dtype=np.int64)
        is_new = blob["is_new"].astype(bool) if "is_new" in blob else np.zeros((0,), dtype=bool)
        arrival_aligned = np.empty(len(arrival_y), dtype=np.int64)
        for i, (true_id, pred_id) in enumerate(zip(arrival_y, arrival_raw)):
            true_id, pred_id = int(true_id), int(pred_id)
            arrival_aligned[i] = pred_id if true_id in oracle else int(locked.get(pred_id, -1))
        stats = per_class_stats(test_y, aligned)
        new_mask = np.isin(test_y, new_classes)
        seen_mask = np.isin(test_y, old_classes) if old_classes else np.zeros(len(test_y), dtype=bool)
        s0_mask = np.isin(test_y, list(oracle))
        rows.append(
            {
                "session": session,
                "acc": accuracy(test_y, aligned),
                "round_acc": accuracy(test_y[new_mask], aligned[new_mask]),
                "seen_acc": None if session == 0 else accuracy(test_y[seen_mask], aligned[seen_mask]),
                "macro": float(np.mean([row["acc"] for row in stats.values()])) if stats else 0.0,
                "per_class": stats,
                "s0_group_acc": accuracy(test_y[s0_mask], aligned[s0_mask]),
                "matched_new": matched_new,
                "arrival_acc": None if session == 0 or len(arrival_y) == 0 else accuracy(arrival_y, arrival_aligned),
                "arrival_leak": None if session == 0 else arrive_leak(arrival_y, is_new, old_classes),
                "test_false_new": false_new,
                "n_registered": int(blob["n_registered"]),
                "n_new_true": int(blob["n_new_true"]),
                "train_s": float(blob["train_s"]),
                "infer_s": float(blob["infer_s"]),
                "classes_now": classes_now,
                "new_classes": new_classes,
                "oracle": oracle,
            }
        )
    return rows


def _mean(values) -> float | None:
    usable = [float(v) for v in values if v is not None]
    if not usable:
        return None
    return float(np.mean(usable))


def _forgetting(rows: list[dict]) -> float | None:
    if len(rows) < 5:
        return None
    oracle = rows[0]["oracle"]
    gaps = []
    for cls in sorted(oracle):
        acc0 = rows[0]["per_class"].get(cls)
        acc4 = rows[4]["per_class"].get(cls)
        if acc0 is None or acc4 is None:
            continue
        gaps.append(float(acc4["acc"]) - float(acc0["acc"]))
    return float(np.mean(gaps)) if gaps else None


def _cell(stats: dict, cls: int) -> str:
    row = stats.get(cls)
    if row is None:
        return ""
    return f"{row['acc']:.4f} ({row['n']})"


def write_report(runs: Path, dest: Path) -> None:
    blocked = {runs.parent / name for name in ("结果.md", "结果_ctdsa.md", "结果_mix20.md")}
    if dest.resolve() in {path.resolve() for path in blocked}:
        raise RuntimeError(f"refusing to overwrite {dest}")
    lines = [
        "# 四条基线在混合划分上的结果",
        "",
        "种子 2026。到达包混入旧类，输入是拉直后补成方阵、最近邻放到 224 的三通道图。",
        "会话准确率按测试窗口等权。平均准确率是五个会话准确率的不加权平均。",
        "这张表不和已发表的五会话平均放在一起：划分和输入都不同，持久编码器不在这次运行里。",
        "",
    ]
    scored: dict[str, dict[str, list[dict]]] = {}
    for method in METHODS:
        scored[method] = {}
        for dataset in DATASETS:
            meta_path = runs / "split" / f"{dataset}.json"
            folder = runs / method / dataset
            if not meta_path.exists() or not (folder / "s4.npz").exists():
                continue
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            scored[method][dataset] = _load_sessions(folder, meta)

    lines.append("## 六个数据集在每个会话上的平均")
    lines.append("")
    lines.append("| 方法 | 会话0 | 会话1 | 会话2 | 会话3 | 会话4 | 平均 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for method in METHODS:
        present = [scored[method][name] for name in DATASETS if name in scored[method]]
        if not present:
            continue
        cells = []
        for session in range(5):
            cells.append(_fmt(_mean([rows[session]["acc"] for rows in present if len(rows) > session])))
        cells.append(_fmt(_mean([_mean([row["acc"] for row in rows]) for rows in present])))
        lines.append(f"| {METHOD_NAMES[method]} | " + " | ".join(cells) + " |")
    lines.append("")

    for method in METHODS:
        if not scored[method]:
            continue
        lines.append(f"## {METHOD_NAMES[method]}")
        lines.append("")
        lines.append(
            "| 数据集 | 会话0 | 会话1 | 会话2 | 会话3 | 会话4 | 平均 | 宏平均 | 遗忘 | 会话4类0 | 会话4类1 | 五轮新增类别数 |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
        dataset_means = []
        for dataset in DATASETS:
            rows = scored[method].get(dataset)
            if not rows:
                continue
            accs = [row["acc"] for row in rows]
            dataset_means.append(_mean(accs))
            deltas = []
            previous = 0
            for row in rows:
                deltas.append(str(int(row["n_registered"] - previous)))
                previous = row["n_registered"]
            last = rows[-1]["per_class"]
            lines.append(
                "| {dataset} | {acc} | {mean} | {macro} | {forget} | {c0} | {c1} | {delta} |".format(
                    dataset=dataset,
                    acc=" | ".join(_fmt(v) for v in accs),
                    mean=_fmt(_mean(accs)),
                    macro=_fmt(_mean([row["macro"] for row in rows])),
                    forget=_fmt(_forgetting(rows)),
                    c0=_cell(last, 0),
                    c1=_cell(last, 1),
                    delta=", ".join(deltas),
                )
            )
        if dataset_means:
            lines.append(f"| 六套平均 |  |  |  |  |  | {_fmt(_mean(dataset_means))} |  |  |  |  |  |")
        lines.append("")
        _extra_tables(lines, method, scored[method])
        _time_table(lines, runs / method)
        _process_notes(lines, runs / method)
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _extra_tables(lines: list[str], method: str, by_dataset: dict[str, list[dict]]) -> None:
    lines.append("### 每轮准确率、已见类准确率、到达包")
    lines.append("")
    lines.append(
        "| 数据集 | 指标 | 会话0 | 会话1 | 会话2 | 会话3 | 会话4 |"
    )
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for dataset in DATASETS:
        rows = by_dataset.get(dataset)
        if not rows:
            continue
        for key, title in (
            ("round_acc", "每轮准确率"),
            ("seen_acc", "已见类准确率"),
            ("arrival_acc", "到达包准确率"),
            ("arrival_leak", "到达包旧类误报"),
            ("test_false_new", "测试集旧类误报"),
            ("matched_new", "新类对上号的比例"),
            ("macro", "宏平均"),
            ("s0_group_acc", "会话0类别组"),
        ):
            cells = [_fmt(row[key]) for row in rows]
            lines.append(f"| {dataset} | {title} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("### 类别数")
    lines.append("")
    lines.append("| 数据集 | 会话 | 已注册 | 相对上一会话新增 | 真实新增 | 估计减真实 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for dataset in DATASETS:
        rows = by_dataset.get(dataset)
        if not rows:
            continue
        previous = 0
        for row in rows:
            delta = int(row["n_registered"] - previous)
            true_new = int(row["n_new_true"])
            lines.append(
                f"| {dataset} | {row['session']} | {row['n_registered']} | {delta} | {true_new} | {delta - true_new} |"
            )
            previous = row["n_registered"]
    lines.append("")
    lines.append("### 每类准确率")
    lines.append("")
    for dataset in DATASETS:
        rows = by_dataset.get(dataset)
        if not rows:
            continue
        classes = sorted({cls for row in rows for cls in row["per_class"]})
        lines.append(f"#### {dataset}")
        lines.append("")
        lines.append("| 类别 | 会话0 | 会话1 | 会话2 | 会话3 | 会话4 | 平均 |")
        lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for cls in classes:
            cells = []
            accs = []
            for row in rows:
                stat = row["per_class"].get(cls)
                if stat is None:
                    cells.append("")
                else:
                    cells.append(f"{stat['acc']:.4f} ({stat['n']})")
                    accs.append(float(stat["acc"]))
            while len(cells) < 5:
                cells.append("")
            lines.append(f"| {cls} | " + " | ".join(cells) + f" | {_fmt(_mean(accs))} |")
        lines.append("")


def _time_table(lines: list[str], method_dir: Path) -> None:
    lines.append("### 训练秒数和测试秒数")
    lines.append("")
    lines.append("| 数据集 | 会话0训练 | 会话0测试 | 会话1训练 | 会话1测试 | 会话2训练 | 会话2测试 | 会话3训练 | 会话3测试 | 会话4训练 | 会话4测试 | 训练合计 | 测试合计 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for dataset in DATASETS:
        folder = method_dir / dataset
        if not (folder / "s4.npz").exists():
            continue
        cells = []
        train_sum = 0.0
        infer_sum = 0.0
        for session in range(5):
            blob = np.load(folder / f"s{session}.npz")
            train_s = float(blob["train_s"])
            infer_s = float(blob["infer_s"])
            train_sum += train_s
            infer_sum += infer_s
            cells.append(f"{train_s:.1f} | {infer_s:.1f}")
        lines.append(f"| {dataset} | " + " | ".join(cells) + f" | {train_sum:.1f} | {infer_sum:.1f} |")
    lines.append("")


def _process_notes(lines: list[str], method_dir: Path) -> None:
    lines.append("### 过程记录")
    lines.append("")
    lines.append("| 数据集 | 会话 | 计划轮次 | 实际轮次 | 批大小 | 学习率 | 到达包条数 | 记忆条数 | 末轮损失 | 类别数搜索 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for dataset in DATASETS:
        path = method_dir / dataset / "process.json"
        if not path.exists():
            continue
        blob = json.loads(path.read_text(encoding="utf-8"))
        for row in blob["sessions"]:
            epochs = row.get("epochs") or []
            last_loss = epochs[-1]["loss"] if epochs else None
            search = row.get("search") or {}
            if epochs and "gmm_components" in epochs[-1]:
                search = dict(search)
                search["gmm_components"] = epochs[-1]["gmm_components"]
            lines.append(
                "| {dataset} | {session} | {planned} | {finished} | {batch} | {lr} | {arrival} | {memory} | {loss} | {search} |".format(
                    dataset=dataset,
                    session=row["session"],
                    planned=row["planned_epochs"],
                    finished=row["finished_epochs"],
                    batch=row["batch_size"],
                    lr=row["lr"],
                    arrival=row["arrival_n"],
                    memory=row["memory_n"],
                    loss=_fmt(last_loss),
                    search=json.dumps(search, ensure_ascii=False),
                )
            )
    lines.append("")
