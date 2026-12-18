"""Fill 结果_旧头门控.md after all 120 gate runs pass the completeness check."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import run

HERE = Path(__file__).resolve().parent
DATASETS = [
    "Fungi",
    "GestureMidAirD1",
    "SwedishLeaf",
    "CharacterTrajectories",
    "DSA",
    "Vibration",
]
GATES = ("cosine", "center", "knn", "seeded")
LABELS = {"cosine": "余弦阈值", "center": "类中心", "knn": "KNN 一致", "seeded": "锚点聚类"}
SEEDS = run.DEFAULT_SEEDS


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _persist(name: str, seed: int) -> dict:
    return _load(HERE / "runs" / "persist" / f"s{seed}" / "m250" / f"{name}.json")


def _gate(gate: str, name: str, seed: int) -> dict:
    return _load(HERE / "runs" / f"gate_{gate}" / f"s{seed}" / "m250" / f"{name}.json")


def _mean(values: list[float]) -> float:
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def _std(values: list[float]) -> float:
    return float(np.std(np.asarray(values, dtype=np.float64), ddof=1))


def _stability(payload: dict) -> float:
    sessions = payload["sessions"]
    previous = {int(key): int(value) for key, value in sessions[0]["head_map"].items()}
    seen = {int(value) for value in sessions[0]["classes"]}
    stable = 0
    total = 0
    for row in sessions[1:]:
        current = {int(key): int(value) for key, value in row["head_map"].items()}
        for label in seen:
            total += 1
            if previous.get(label) == current.get(label):
                stable += 1
        previous = current
        seen.update(int(value) for value in row["classes"])
    if total == 0:
        raise RuntimeError("没有旧类可比较头编号")
    return stable / total


def _baseline_flow(payload: dict) -> dict[str, float]:
    sessions = payload["sessions"]
    seen: set[int] = set(int(value) for value in sessions[0]["classes"])
    old_to_new = old_unlabeled = old_total = 0
    new_to_new = new_unlabeled = new_total = 0
    dominated = []
    for row in sessions[1:]:
        session_new = {int(value) for value in row["classes"]}
        dom = 0
        for band in row["cluster_bands"]:
            classes = {int(key): int(value) for key, value in band["classes"].items()}
            count = int(band["count"])
            n_old = sum(value for key, value in classes.items() if key in seen)
            n_new = sum(value for key, value in classes.items() if key in session_new)
            if count >= 5:
                old_to_new += n_old
                new_to_new += n_new
                if n_old * 2 > count:
                    dom += 1
            else:
                old_unlabeled += n_old
                new_unlabeled += n_new
            old_total += n_old
            new_total += n_new
        dominated.append(dom)
        seen.update(session_new)
    return {
        "accuracy": float(payload["mean_accuracy"]),
        "known": _mean([float(row["score"]["known_accuracy"]) for row in sessions[1:]]),
        "new": _mean([float(row["score"]["new_accuracy"]) for row in sessions[1:]]),
        "old_to_new": old_to_new / old_total,
        "old_head": _mean(dominated),
        "swallowed": 0.0,
        "recycled": 0.0,
        "old_unlabeled": old_unlabeled / old_total,
        "new_unlabeled": new_unlabeled / new_total,
        "stability": _stability(payload),
    }


def _gate_flow(payload: dict) -> dict[str, float]:
    sessions = payload["sessions"]
    old_recycled = old_to_new = old_unlabeled = 0
    new_swallowed = new_to_new = new_unlabeled = 0
    dominated = []
    for row in sessions[1:]:
        old_recycled += int(row["n_old_recycled"])
        old_to_new += int(row["n_old_to_new"])
        old_unlabeled += int(row["n_old_unlabeled"])
        new_swallowed += int(row["n_new_swallowed"])
        new_to_new += int(row["n_new_to_new"])
        new_unlabeled += int(row["n_new_unlabeled"])
        dominated.append(int(row["n_old_dominated"]))
    old_total = old_recycled + old_to_new + old_unlabeled
    new_total = new_swallowed + new_to_new + new_unlabeled
    if old_total == 0 or new_total == 0:
        raise RuntimeError(f"{payload.get('dataset')} 到达窗口计数为空")
    return {
        "accuracy": float(payload["mean_accuracy"]),
        "known": _mean([float(row["score"]["known_accuracy"]) for row in sessions[1:]]),
        "new": _mean([float(row["score"]["new_accuracy"]) for row in sessions[1:]]),
        "old_to_new": old_to_new / old_total,
        "old_head": _mean(dominated),
        "swallowed": new_swallowed / new_total,
        "recycled": old_recycled / old_total,
        "old_unlabeled": old_unlabeled / old_total,
        "new_unlabeled": new_unlabeled / new_total,
        "stability": _stability(payload),
    }


def _cell(mean: float, std: float | None) -> str:
    if std is None:
        return f"{mean:.4f}"
    return f"{mean:.4f} ± {std:.4f}"


def _table(title: str, note: str, metric: str, arms: dict[str, dict[str, dict[str, float]]], paired: bool) -> str:
    header = "| 数据集 | 无门控 | 余弦阈值 | 类中心 | KNN 一致 | 锚点聚类 |"
    lines = [f"### {title}", "", note, "", header, "| --- | ---: | ---: | ---: | ---: | ---: |"]
    dataset_means = {arm: [] for arm in ("base", *GATES)}
    for name in DATASETS:
        row = [name]
        for arm in ("base", *GATES):
            values = [arms[arm][name][seed][metric] for seed in SEEDS]
            if paired and arm == "base":
                row.append("0")
                dataset_means[arm].append(0.0)
                continue
            if paired:
                deltas = [arms[arm][name][seed][metric] - arms["base"][name][seed][metric] for seed in SEEDS]
                row.append(_cell(_mean(deltas), _std(deltas)))
                dataset_means[arm].append(_mean(deltas))
            else:
                row.append(_cell(_mean(values), _std(values)))
                dataset_means[arm].append(_mean(values))
        lines.append("| " + " | ".join(row) + " |")
    summary = ["六数据集平均"]
    for arm in ("base", *GATES):
        if paired and arm == "base":
            summary.append("0")
        else:
            summary.append(f"{_mean(dataset_means[arm]):.4f}")
    lines.append("| " + " | ".join(summary) + " |")
    return "\n".join(lines)


def _diagnostics(payloads: dict[str, dict[str, dict[int, dict]]]) -> str:
    lines = ["## 门控诊断", ""]
    for gate, label in (("cosine", "余弦阈值"), ("center", "类中心")):
        bits = []
        for name in DATASETS:
            taus, knowns, radii = [], [], []
            for seed in SEEDS:
                for row in payloads[gate][name][seed]["sessions"][1:]:
                    if row.get("tau") is not None:
                        taus.append(float(row["tau"]))
                    if row.get("known_fraction") is not None:
                        knowns.append(float(row["known_fraction"]))
                    if row.get("max_radius") is not None:
                        radii.append(float(row["max_radius"]))
            if gate == "cosine":
                bits.append(f"{name} τ {_mean(taus):.4f}，已知比例 {_mean(knowns):.4f}")
            else:
                bits.append(f"{name} 最大半径 {_mean(radii):.4f}，已知比例 {_mean(knowns):.4f}")
        lines.append(f"{label}：" + "；".join(bits) + "。")
        lines.append("")
    return "\n".join(lines)


def _decide(arms: dict[str, dict[str, dict[int, dict]]]) -> str:
    def six(gate: str, metric: str, paired: bool) -> float:
        values = []
        for name in DATASETS:
            seed_values = []
            for seed in SEEDS:
                current = arms[gate][name][seed][metric]
                if paired:
                    current -= arms["base"][name][seed][metric]
                seed_values.append(current)
            values.append(_mean(seed_values))
        return _mean(values)

    def vib(gate: str, metric: str, paired: bool) -> float:
        values = []
        for seed in SEEDS:
            current = arms[gate]["Vibration"][seed][metric]
            if paired:
                current -= arms["base"]["Vibration"][seed][metric]
            values.append(current)
        return _mean(values)

    held = []
    for gate in GATES:
        ok = (
            six(gate, "swallowed", False) <= 0.05
            and vib(gate, "swallowed", False) <= 0.05
            and six(gate, "new", True) >= -0.01
            and vib(gate, "new", True) >= -0.01
            and six(gate, "stability", True) >= -0.05
            and vib(gate, "stability", True) >= -0.05
            and six(gate, "old_to_new", True) <= -0.05
            and vib(gate, "old_to_new", True) <= -0.05
        )
        if ok:
            held.append(gate)
    if not held:
        return "四道门都没有同时守住六数据集平均和振动，也没有把旧窗进入新头的比例降下至少 0.05。"
    ranked = sorted(held, key=lambda gate: six(gate, "old_to_new", True))
    best_drop = six(ranked[0], "old_to_new", True)
    close = [gate for gate in ranked if abs(six(gate, "old_to_new", True) - best_drop) < 0.01]
    best = max(close, key=lambda gate: six(gate, "accuracy", True))
    return f"达到预定标准的是{LABELS[best]}。"


def main() -> None:
    missing = []
    for gate in GATES:
        for seed in SEEDS:
            for name in DATASETS:
                out = HERE / "runs" / f"gate_{gate}" / f"s{seed}" / "m250" / f"{name}.json"
                pred = out.with_name(f"{name}_pred.npz")
                reason = run._gate_complete(out, pred, gate)
                if reason:
                    missing.append(f"{gate} {name} s{seed}: {reason}")
    if missing:
        print(f"incomplete {len(missing)}")
        print("\n".join(missing[:30]))
        raise SystemExit(1)
    arms: dict[str, dict[str, dict[int, dict]]] = {"base": {}}
    raw = {"base": {}}
    for name in DATASETS:
        arms["base"][name] = {}
        raw["base"][name] = {}
        for seed in SEEDS:
            payload = _persist(name, seed)
            arms["base"][name][seed] = _baseline_flow(payload)
            raw["base"][name][seed] = payload
    for gate in GATES:
        arms[gate] = {}
        raw[gate] = {}
        for name in DATASETS:
            arms[gate][name] = {}
            raw[gate][name] = {}
            for seed in SEEDS:
                payload = _gate(gate, name, seed)
                arms[gate][name][seed] = _gate_flow(payload)
                raw[gate][name][seed] = payload
    parts = [
        "# 旧头门控结果",
        "",
        "无门控是持久编码器。格子是五颗种子的平均 ± 样本标准差。六数据集平均只报六个数据集平均的算术平均。配对差是同一颗种子的门控减去无门控，再对五颗种子平均。",
        "",
        _table("表 1  会话平均准确率", "五个会话的联合准确率。", "accuracy", arms, False),
        "",
        _table("表 2  旧类测试准确率", "会话 1 到 4 的 known_accuracy 先平均。", "known", arms, False),
        "",
        _table("表 3  新类测试准确率", "会话 1 到 4 的 new_accuracy 先平均。", "new", arms, False),
        "",
        _table("表 4  旧窗进入新头的比例", "会话 1 到 4 的计数先合并再相除。", "old_to_new", arms, False),
        "",
        _table("表 5  每会话旧窗头数", "会话 1 到 4 的旧窗头个数先平均。", "old_head", arms, False),
        "",
        _table("表 6  新窗误收比例", "新窗被写成已有头的比例。", "swallowed", arms, False),
        "",
        _table("表 7  旧窗回收比例", "旧窗被写成已有头的比例。", "recycled", arms, False),
        "",
        _table("表 8  旧窗未登记比例", "旧窗目标为 −1 的比例。", "old_unlabeled", arms, False),
        "",
        _table("表 9  新窗未登记比例", "新窗目标为 −1 的比例。", "new_unlabeled", arms, False),
        "",
        _table("表 10  旧类头编号稳定性", "本会话头编号与上一会话相同的旧类比例。", "stability", arms, False),
        "",
        "## 配对差",
        "",
        "无门控列是 0。差为正表示门控更高。",
        "",
        _table("表 1 配对差  会话平均准确率", "门控减去无门控。", "accuracy", arms, True),
        "",
        _table("表 3 配对差  新类测试准确率", "门控减去无门控。", "new", arms, True),
        "",
        _table("表 4 配对差  旧窗进入新头的比例", "门控减去无门控。负值表示旧窗更少进入新头。", "old_to_new", arms, True),
        "",
        _table("表 6 配对差  新窗误收比例", "门控减去无门控。", "swallowed", arms, True),
        "",
        _table("表 8 配对差  旧窗未登记比例", "门控减去无门控。", "old_unlabeled", arms, True),
        "",
        _table("表 9 配对差  新窗未登记比例", "门控减去无门控。", "new_unlabeled", arms, True),
        "",
        _table("表 10 配对差  旧类头编号稳定性", "门控减去无门控。", "stability", arms, True),
        "",
        _diagnostics(raw),
        "## 结论",
        "",
        "守住要求六数据集平均和振动同时满足：新窗误收不超过 0.05，新类准确率配对差不低于 −0.01，头编号稳定性配对差不低于 −0.05，旧窗进入新头的配对差不高于 −0.05。",
        "",
        _decide(arms),
        "",
    ]
    destination = HERE / "结果_旧头门控.md"
    destination.write_text("\n".join(parts), encoding="utf-8")
    print(f"wrote {destination}")


if __name__ == "__main__":
    main()
