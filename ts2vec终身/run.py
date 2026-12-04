"""Ten one-change trials of a persistent TS2Vec. Session 0 is trained once per dataset."""

from __future__ import annotations

import json
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cluster_bench"))
sys.path.insert(0, str(ROOT / "opentfd"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from datautil import DATASETS, load_dataset  # noqa: E402
from data import five_sessions  # noqa: E402
from loop import run_lifelong  # noqa: E402

ORDER = ["Fungi", "GestureMidAirD1", "SwedishLeaf", "CharacterTrajectories", "DSA"]
MMAX = {"Fungi": 4, "GestureMidAirD1": 6, "SwedishLeaf": 3, "CharacterTrajectories": 4, "DSA": 4}
PUBLISHED = {
    "Fungi": {"mean": 0.4406, "c0": 1.0, "c1": 1.0},
    "GestureMidAirD1": {"mean": 0.3179, "c0": 0.75, "c1": 0.0},
    "SwedishLeaf": {"mean": 0.6533, "c0": 0.2632, "c1": 1.0},
    "CharacterTrajectories": {"mean": 0.9646, "c0": 1.0, "c1": 1.0},
    "DSA": {"mean": 0.7046, "c0": 1.0, "c1": 1.0},
}
HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
HOURS = 8.0
BASE = {
    "sil_floor": 0.25,
    "k_rule": "max",
    "proto_coef": 0.0,
    "epochs_s0": 40,
    "epochs_s1": 30,
    "min_register": 5,
    "arrival_steps": 0,
    "head_init": "mean",
    "memory_old_only": False,
    "batch_size": 128,
    "memory_slots": 2000,
    "seed": 0,
    "chunk": 32,
}


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sessions(name: str):
    x, y = load_dataset(name)
    spec = DATASETS[name]
    if tuple(x.shape[1:]) != (spec["channels"], spec["length"]):
        raise RuntimeError(f"{name} 形状是 {tuple(x.shape[1:])}")
    sessions = five_sessions(x, y, seed=0)
    m_max = max(len(session["classes"]) for session in sessions)
    if m_max != MMAX[name]:
        raise RuntimeError(f"{name} m_max 是 {m_max}")
    return sessions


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


def _save_s0(name: str, state: dict) -> None:
    path = RUNS / "s0" / f"{name}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def _load_s0(name: str) -> dict:
    return torch.load(RUNS / "s0" / f"{name}.pt", map_location="cpu", weights_only=False)


def _cfg(name: str, sessions, version: str, knobs: dict) -> dict:
    cfg = dict(BASE)
    cfg.update(knobs)
    cfg["dataset"] = name
    cfg["version"] = version
    cfg["sessions"] = sessions
    cfg["m_max"] = MMAX[name]
    return cfg


def _run_dataset(name: str, sessions, version: str, knobs: dict, reuse: bool) -> dict:
    cfg = _cfg(name, sessions, version, knobs)
    state = _load_s0(name) if reuse else None
    result, state = run_lifelong(cfg, state)
    if not reuse:
        _save_s0(name, state)
    path = RUNS / version / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_plain(result), ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def _mean(results: dict) -> float:
    return float(np.mean([results[name]["mean_accuracy"] for name in ORDER]))


def _s4(result: dict) -> dict:
    return result["sessions"][-1]["score"]


def _old_worse(new: dict, old: dict) -> int:
    count = 0
    for name in ORDER:
        left = _s4(new[name])
        right = _s4(old[name])
        if left["class0_accuracy"] < right["class0_accuracy"] - 1e-8 or left["class1_accuracy"] < right["class1_accuracy"] - 1e-8:
            count += 1
    return count


def _accept(new: dict, old: dict) -> bool:
    if _mean(new) < _mean(old) - 1e-8:
        return False
    return _old_worse(new, old) < 3


def _silhouettes(results: dict) -> list[float]:
    values = []
    for name in ORDER:
        for row in results[name]["sessions"][1:]:
            if row["silhouette"] is not None:
                values.append(float(row["silhouette"]))
    return values


def _between_floor(results: dict) -> int:
    count = 0
    for name in ORDER:
        for row in results[name]["sessions"][1:]:
            score = row["silhouette"]
            if row["k"] == 1 and score is not None and 0.15 <= float(score) < 0.25:
                count += 1
                break
    return count


def _published_old_drop(results: dict) -> int:
    count = 0
    for name in ORDER:
        score = _s4(results[name])
        published = PUBLISHED[name]
        if score["class0_accuracy"] < published["c0"] - 1e-8 or score["class1_accuracy"] < published["c1"] - 1e-8:
            count += 1
    return count


def _line(name: str, result: dict) -> str:
    cells = []
    ks = []
    regs = ["0"]
    for row in result["sessions"]:
        cells.append(f"{row['score']['accuracy']:.4f}")
        if row["session"] == 0:
            continue
        ks.append("-" if row["k"] is None else str(row["k"]))
        regs.append(str(row["registered_new"]))
    last = _s4(result)
    return (
        f"| {name} | {' | '.join(cells)} | {result['mean_accuracy']:.4f} | "
        f"{last['class0_accuracy']:.4f} | {last['class1_accuracy']:.4f} | {','.join(regs)} | {','.join(ks)} |"
    )


def _write(log: list[dict], kept_name: str, kept_knobs: dict) -> None:
    lines = [
        "# 持久 TS2Vec 十版",
        "",
        "一个 TS2Vec 编码器和余弦头。会话 0 的检查点只训一次。后面的版本从该检查点重跑会话 1 到 4。",
        "变差的改动已退回。对照数字来自 `OpenTFD/ts2vec注册/结果.md`，那里的文件没有改。",
        "",
        f"留下的版本是 {kept_name}。相对第一版的改动：`{json.dumps(kept_knobs, ensure_ascii=False)}`。",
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
            lines.append(f"五套平均 { _mean(item['results']):.4f}。")
            lines.append("")
    (HERE / "结果.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    started = time.time()
    _seed(0)
    sessions = {name: _sessions(name) for name in ORDER}
    log = []
    print("v1 baseline", flush=True)
    v1 = {name: _run_dataset(name, sessions[name], "v1", {}, False) for name in ORDER}
    log.append({"name": "v1", "title": "基线", "status": "留下", "reason": "第一版，没有对照中的前一版。", "results": v1})
    kept = v1
    kept_knobs: dict = {}
    kept_name = "v1"
    _write(log, kept_name, kept_knobs)
    v5_kept = False

    def expired() -> bool:
        return (time.time() - started) > HOURS * 3600

    menu = [
        ("v2", "到达包短对比", lambda: float(np.median(_silhouettes(kept))) < 0.15 if _silhouettes(kept) else False, {"arrival_steps": 50}),
        ("v3", "轮廓下限 0.15", lambda: _between_floor(kept) >= 2, {"sil_floor": 0.15}),
        ("v4", "0.05 内取最大 k", lambda: True, {"k_rule": "margin"}),
        ("v5", "原型蒸馏 0.1", lambda: _published_old_drop(kept) >= 3, {"proto_coef": 0.1}),
        ("v6", "蒸馏系数 0.3", lambda: v5_kept, {"proto_coef": 0.3}),
        ("v7", "后续轮数 10", lambda: True, {"epochs_s1": 10}),
        ("v8", "最少样本数 3", lambda: True, {"min_register": 3}),
        ("v9", "新头随机初始化", lambda: True, {"head_init": "random"}),
        ("v10", "记忆损失只看旧头", lambda: True, {"memory_old_only": True}),
    ]
    for name, title, gate, delta in menu:
        if expired():
            log.append({"name": name, "title": title, "status": "未跑", "reason": "8 小时到点。", "results": None})
            continue
        if not gate():
            log.append({"name": name, "title": title, "status": "跳过", "reason": "当前结果对不上这项的触发条件。", "results": None})
            _write(log, kept_name, kept_knobs)
            continue
        trial = dict(kept_knobs)
        trial.update(delta)
        print(f"{name} {title} {trial}", flush=True)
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
            if name == "v5":
                v5_kept = True
            status = "留下"
            reason = f"五套平均 {_mean(results):.4f}，相对上一留下版本没有退步。"
        else:
            status = "退回"
            reason = f"五套平均 {_mean(results):.4f}，低于留下版本 {_mean(kept):.4f}，或会话 4 旧类在三套以上变差。"
        log.append({"name": name, "title": title, "status": status, "reason": reason, "results": results})
        _write(log, kept_name, kept_knobs)
    _write(log, kept_name, kept_knobs)


if __name__ == "__main__":
    main()
