"""Six structural trials after version 9. Session 0 checkpoints are reused."""

from __future__ import annotations

import json
import time
import traceback

import numpy as np

from run import (
    MMAX,
    ORDER,
    _line,
    _load_s0,
    _mean,
    _old_worse,
    _plain,
    _run_dataset,
    _s4,
    _sessions,
)

HERE_NAME = "结果_ctdsa.md"
HOURS = 8.0
PDF_SESSION4 = {"CharacterTrajectories": 0.9538, "DSA": 0.5627}
FOCUS = ("CharacterTrajectories", "DSA")
V9 = {
    "sil_floor": 0.25,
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
    "seed": 0,
    "chunk": 32,
    "joint_step": False,
    "probe": False,
    "align": False,
    "bisect": False,
    "orthogonal": False,
    "stable_k": False,
}
STRUCTURES = (
    ("joint_step", "同源更新"),
    ("probe", "普查网络"),
    ("align", "普查对齐"),
    ("bisect", "递归二分"),
    ("orthogonal", "正交补头行"),
    ("stable_k", "稳定性选 K"),
)


def _load_v9() -> dict:
    from run import RUNS

    results = {}
    for name in ORDER:
        results[name] = json.loads((RUNS / "v9" / f"{name}.json").read_text(encoding="utf-8"))
    return results


def _session4_sum(results: dict) -> float:
    return float(sum(_s4(results[name])["accuracy"] for name in FOCUS))


def _accept(new: dict, old: dict) -> bool:
    if _mean(new) < _mean(old) - 1e-8:
        return False
    if _session4_sum(new) < _session4_sum(old) - 1e-8:
        return False
    return _old_worse(new, old) < 3


def _goal(results: dict) -> bool:
    for name, target in PDF_SESSION4.items():
        if _s4(results[name])["accuracy"] < target - 1e-8:
            return False
    return True


def _rounds(results: dict, name: str, pred) -> int:
    return sum(1 for row in results[name]["sessions"][1:] if pred(row))


def _needs_probe(results: dict) -> bool:
    short_ct = _rounds(results, "CharacterTrajectories", lambda row: (row["k"] or 0) < 3)
    short_dsa = _rounds(results, "DSA", lambda row: row["k"] == 2)
    return short_ct > 0 or short_dsa >= 2


def _needs_bisect(results: dict) -> bool:
    for name in FOCUS:
        for row in results[name]["sessions"][1:]:
            k = row["k"] or 0
            big = row.get("max_cluster")
            if k < MMAX[name] and (big is None or int(big) >= 10):
                return True
    return False


def _needs_orthogonal(results: dict) -> bool:
    for name in FOCUS:
        known = _s4(results[name]).get("known_accuracy")
        if known is not None and float(known) < 0.85:
            return True
    return False


def _needs_stable(results: dict) -> bool:
    return any(_rounds(results, name, lambda row: row["k"] == 2) >= 2 for name in FOCUS)


def _structures(knobs: dict) -> str:
    kept = [title for key, title in STRUCTURES if knobs.get(key)]
    if not kept:
        return "没有。这一版就是第 9 版。"
    return "、".join(kept) + "。"


def _focus_line(results: dict) -> str:
    parts = []
    for name in FOCUS:
        score = _s4(results[name])
        known = score.get("known_accuracy")
        known_text = "-" if known is None else f"{float(known):.4f}"
        parts.append(f"{name} 会话4 {score['accuracy']:.4f}，已见类 {known_text}")
    return "；".join(parts) + "。"


def _write(log: list[dict], kept_name: str, kept_knobs: dict) -> None:
    from run import HERE

    lines = [
        "# 第 9 版之后的结构改动",
        "",
        "起点是第 9 版。会话 0 使用已有检查点。变差的结构已退回。",
        f"留下的版本是 {kept_name}。相对第 9 版多出来的结构：{_structures(kept_knobs)}",
        "",
    ]
    for item in log:
        lines.append(f"## {item['name']} {item['title']}：{item['status']}")
        lines.append("")
        lines.append(item["reason"])
        lines.append("")
        if item.get("results"):
            lines.append("| 数据集 | 会话0 | 会话1 | 会话2 | 会话3 | 会话4 | 平均 | 会话4类0 | 会话4类1 | 保留头 | 选出的K |")
            lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
            for name in ORDER:
                lines.append(_line(name, item["results"][name]))
            lines.append("")
            lines.append(f"五套平均 {_mean(item['results']):.4f}。{_focus_line(item['results'])}")
            lines.append("")
    (HERE / HERE_NAME).write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    started = time.time()
    sessions = {name: _sessions(name) for name in ORDER}
    for name in ORDER:
        _load_s0(name)
    kept = _load_v9()
    kept_knobs = dict(V9)
    kept_name = "v9"
    log = [{
        "name": "v9",
        "title": "随机初值",
        "status": "起点",
        "reason": "已有结果，这一轮不重训。",
        "results": kept,
    }]
    _write(log, kept_name, kept_knobs)

    def expired() -> bool:
        return (time.time() - started) > HOURS * 3600

    menu = [
        ("v11", "同源更新", lambda: True, {"joint_step": True}),
        ("v12", "普查网络", lambda: _needs_probe(kept), {"probe": True}),
        ("v13", "普查对齐", lambda: bool(kept_knobs.get("probe")), {"align": True}),
        ("v14", "递归二分", lambda: _needs_bisect(kept), {"bisect": True}),
        ("v15", "正交补头行", lambda: _needs_orthogonal(kept), {"orthogonal": True}),
        ("v16", "稳定性选 K", lambda: _needs_stable(kept), {"stable_k": True}),
    ]
    stop_reason = None
    for name, title, gate, delta in menu:
        if stop_reason is not None:
            log.append({"name": name, "title": title, "status": "未跑", "reason": stop_reason, "results": None})
            continue
        if expired():
            stop_reason = "8 小时到点。"
            log.append({"name": name, "title": title, "status": "未跑", "reason": stop_reason, "results": None})
            continue
        if not gate():
            log.append({"name": name, "title": title, "status": "跳过", "reason": "当前结果对不上这项的触发条件。", "results": None})
            _write(log, kept_name, kept_knobs)
            continue
        trial = dict(kept_knobs)
        trial.update(delta)
        print(f"{name} {title} { {key: trial[key] for key, _title in STRUCTURES} }", flush=True)
        try:
            results = {dataset: _run_dataset(dataset, sessions[dataset], name, trial, True) for dataset in ORDER}
        except Exception:
            traceback.print_exc()
            log.append({"name": name, "title": title, "status": "失败", "reason": traceback.format_exc(), "results": None})
            _write(log, kept_name, kept_knobs)
            continue
        if _accept(results, kept):
            kept = results
            kept_knobs = trial
            kept_name = name
            status = "留下"
            reason = (
                f"五套平均 {_mean(results):.4f}，两套会话 4 之和 {_session4_sum(results):.4f}，"
                "相对上一留下版本没有退步。"
            )
        else:
            status = "退回"
            reason = (
                f"五套平均 {_mean(results):.4f}，两套会话 4 之和 {_session4_sum(results):.4f}。"
                f"留下版本的五套平均是 {_mean(kept):.4f}，两套会话 4 之和是 {_session4_sum(kept):.4f}。"
            )
        log.append({"name": name, "title": title, "status": status, "reason": reason, "results": results})
        _write(log, kept_name, kept_knobs)
        if status == "留下" and _goal(kept):
            stop_reason = "CharacterTrajectories 与 DSA 的会话 4 已不低于 PDF 最高轮廓表的 0.9538 和 0.5627。"
    _write(log, kept_name, kept_knobs)


def continue_v16() -> None:
    """Run stability selection on the kept v15 knobs. Does not rewrite earlier sections."""
    from run import RUNS

    sessions = {name: _sessions(name) for name in ORDER}
    kept = {
        name: json.loads((RUNS / "v15" / f"{name}.json").read_text(encoding="utf-8"))
        for name in ORDER
    }
    trial = dict(V9)
    trial.update(joint_step=True, probe=True, orthogonal=True, stable_k=True)
    print("v16 on v15", {key: trial[key] for key, _title in STRUCTURES}, flush=True)
    results = {dataset: _run_dataset(dataset, sessions[dataset], "v16", trial, True) for dataset in ORDER}
    accepted = _accept(results, kept)
    print(
        f"decision {'留下' if accepted else '退回'} mean {_mean(results):.4f} "
        f"pair {_session4_sum(results):.4f} kept_mean {_mean(kept):.4f} kept_pair {_session4_sum(kept):.4f}",
        flush=True,
    )
    print(_focus_line(results), flush=True)
    for name in ORDER:
        print(_line(name, results[name]), flush=True)


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "v16":
        continue_v16()
    else:
        main()
