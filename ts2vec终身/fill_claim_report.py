"""Write 结果_创新点对照.md after the five claim ablations finish."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
OUT = HERE / "结果_创新点对照.md"
ORDER = [
    "Fungi",
    "GestureMidAirD1",
    "SwedishLeaf",
    "CharacterTrajectories",
    "DSA",
    "Vibration",
]
SEEDS = [2022, 2023, 2024, 2025, 2026]
ARMS = [
    ("persist", None, "基线"),
    ("no_discover", "no_discover", "不开新头"),
    ("oracle_k", "oracle_k", "告知新类数"),
    ("no_memory", "no_memory", "不用记忆"),
    ("static_quota", "static_quota", "固定配额"),
    ("no_confirm", "no_confirm", "不做确认"),
]
FLAGS = ["no_discover", "oracle_k", "no_memory", "static_quota", "no_confirm"]


def _check(payload: dict, flag: str | None, path: str) -> str:
    if not math.isfinite(float(payload.get("mean_accuracy", float("nan")))):
        return f"{path} 准确率无效"
    if len(payload.get("sessions") or []) != 5:
        return f"{path} 会话数不是 5"
    if flag is None:
        return ""
    if not payload.get(flag):
        return f"{path} 没有 {flag}"
    others = [name for name in FLAGS if name != flag and payload.get(name)]
    if others:
        return f"{path} 同时打开了 {others}"
    if payload.get("probe") not in (False, 0):
        return f"{path} 探针不是关闭"
    if not payload.get("peak_curve"):
        return f"{path} 锋曲线不是打开"
    return ""


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _std(values: list[float]) -> float:
    center = _mean(values)
    return math.sqrt(sum((value - center) ** 2 for value in values) / (len(values) - 1))


def _new_accuracy(payload: dict) -> float:
    later = payload["sessions"][1:]
    return _mean([float(row["score"]["new_accuracy"]) for row in later])


def _registered(payload: dict) -> float:
    later = payload["sessions"][1:]
    return _mean([float(row["registered_new"]) for row in later])


def _chosen_k(payload: dict) -> float:
    later = payload["sessions"][1:]
    return _mean([0.0 if row.get("k") is None else float(row["k"]) for row in later])


def _oracle_k(payload: dict) -> float:
    later = payload["sessions"][1:]
    return _mean([float(row["oracle_k"]) for row in later])


def _memory(payload: dict) -> float:
    later = payload["sessions"][1:]
    return _mean([float(row["n_memory"]) for row in later])


def _cell(values: list[float]) -> str:
    return f"{_mean(values):.4f}"


def _paired(arm_values: list[float], base_values: list[float]) -> str:
    delta = [arm - base for arm, base in zip(arm_values, base_values)]
    return f"{_mean(delta):+.4f}±{_std(delta):.4f}"


def _table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] + ["---:"] * (len(headers) - 1)) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def main() -> int:
    missing = []
    data: dict[tuple[str, str, int], dict] = {}
    for arm, flag, _title in ARMS:
        for dataset in ORDER:
            for seed in SEEDS:
                path = RUNS / arm / f"s{seed}" / "m250" / f"{dataset}.json"
                if not path.is_file():
                    missing.append(str(path))
                    continue
                payload = json.loads(path.read_text(encoding="utf-8"))
                reason = _check(payload, flag, str(path))
                if reason:
                    missing.append(reason)
                    continue
                data[(arm, dataset, seed)] = payload
    if missing:
        print(f"未齐 {len(missing)}", flush=True)
        for item in missing[:30]:
            print(item, flush=True)
        return 1

    def series(arm: str, dataset: str, getter) -> list[float]:
        return [getter(data[(arm, dataset, seed)]) for seed in SEEDS]

    def dataset_means(arm: str, getter) -> list[float]:
        return [_mean(series(arm, dataset, getter)) for dataset in ORDER]

    accuracy = lambda payload: float(payload["mean_accuracy"])
    headers = ["数据集", *[title for _arm, _flag, title in ARMS]]
    rows = []
    for dataset in ORDER:
        rows.append([dataset, *[_cell(series(arm, dataset, accuracy)) for arm, _flag, _title in ARMS]])
    six = ["六数据集平均"]
    for arm, _flag, _title in ARMS:
        six.append(f"{_mean(dataset_means(arm, accuracy)):.4f}")
    rows.append(six)
    parts = [
        "# 创新点对照",
        "",
        "基线是持久编码器，探针关闭，锋曲线打开，每步正交，类均值交叉熵，记忆取最远点，记忆槽 250。种子 2022–2026。格子是五个会话准确率的平均，再对五颗种子取平均。六数据集平均不再计算标准差。",
        "",
        "不开新头：会话 1 到 4 不聚类、不开头，到达窗口的目标全是 -1，不进入新类损失；历史记忆仍参加训练。告知新类数：k 用该会话新类别个数，超过 8 或窗口数允许的上限时截断；类别编号不进入聚类分配，也不进入损失。不用记忆：会话 1 到 4 的损失不含历史样本。固定配额：每头条数冻结为会话 0 的配额，之后不按开放头数重分。不做确认：伪标签窗口全部写入记忆，训练后不关闭新头。",
        "",
        "## 表 1  五会话平均准确率",
        "",
        _table(headers, rows),
        "",
        "## 表 2  相对基线的配对差",
        "",
    ]
    pair_headers = ["数据集", "不开新头", "告知新类数", "不用记忆", "固定配额", "不做确认"]
    pair_arms = ["no_discover", "oracle_k", "no_memory", "static_quota", "no_confirm"]
    pair_rows = []
    for dataset in ORDER:
        base = series("persist", dataset, accuracy)
        pair_rows.append([dataset, *[_paired(series(arm, dataset, accuracy), base) for arm in pair_arms]])
    six_pair = ["六数据集平均"]
    for arm in pair_arms:
        deltas = []
        for dataset in ORDER:
            base = series("persist", dataset, accuracy)
            got = series(arm, dataset, accuracy)
            deltas.append(_mean([item - ref for item, ref in zip(got, base)]))
        six_pair.append(f"{_mean(deltas):+.4f}")
    pair_rows.append(six_pair)
    parts.extend([_table(pair_headers, pair_rows), ""])

    parts.extend(["## 表 3  会话 1–4 的新类准确率", ""])
    new_headers = ["数据集", "基线", "不开新头", "告知新类数"]
    new_rows = []
    for dataset in ORDER:
        new_rows.append([
            dataset,
            _cell(series("persist", dataset, _new_accuracy)),
            _cell(series("no_discover", dataset, _new_accuracy)),
            _cell(series("oracle_k", dataset, _new_accuracy)),
        ])
    new_six = ["六数据集平均"]
    for arm in ("persist", "no_discover", "oracle_k"):
        new_six.append(f"{_mean(dataset_means(arm, _new_accuracy)):.4f}")
    new_rows.append(new_six)
    parts.extend([_table(new_headers, new_rows), ""])

    parts.extend(["## 表 4  选中的类数", ""])
    k_headers = ["数据集", "基线轮廓系数", "告知的新类数", "告知后实际使用"]
    k_rows = []
    for dataset in ORDER:
        k_rows.append([
            dataset,
            _cell(series("persist", dataset, _chosen_k)),
            _cell(series("oracle_k", dataset, _oracle_k)),
            _cell(series("oracle_k", dataset, _chosen_k)),
        ])
    parts.extend([_table(k_headers, k_rows), ""])

    parts.extend(["## 表 5  遗忘、实存和登记头数", ""])
    extra_headers = ["数据集", "基线遗忘", "不用记忆遗忘", "固定配额实存", "基线登记新头", "不做确认登记新头"]
    extra_rows = []
    for dataset in ORDER:
        extra_rows.append([
            dataset,
            _cell(series("persist", dataset, lambda item: float(item["mean_forgetting"]))),
            _cell(series("no_memory", dataset, lambda item: float(item["mean_forgetting"]))),
            _cell(series("static_quota", dataset, _memory)),
            _cell(series("persist", dataset, _registered)),
            _cell(series("no_confirm", dataset, _registered)),
        ])
    parts.extend([_table(extra_headers, extra_rows), ""])

    def six_delta(arm: str, getter) -> tuple[float, float]:
        dataset_delta = []
        vibration_delta = None
        for dataset in ORDER:
            base = series("persist", dataset, getter)
            got = series(arm, dataset, getter)
            delta = _mean([item - ref for item, ref in zip(got, base)])
            dataset_delta.append(delta)
            if dataset == "Vibration":
                vibration_delta = delta
        return _mean(dataset_delta), float(vibration_delta)

    discover_acc = six_delta("no_discover", accuracy)
    discover_new = six_delta("no_discover", _new_accuracy)
    oracle_acc = six_delta("oracle_k", accuracy)
    oracle_new = six_delta("oracle_k", _new_accuracy)
    memory_acc = six_delta("no_memory", accuracy)
    quota_acc = six_delta("static_quota", accuracy)
    confirm_acc = six_delta("no_confirm", accuracy)
    parts.extend([
        "## 读法",
        "",
        f"不开新头减去基线：六数据集平均 {discover_acc[0]:+.4f}，振动 {discover_acc[1]:+.4f}。会话 1–4 新类准确率的差是六数据集平均 {discover_new[0]:+.4f}，振动 {discover_new[1]:+.4f}。差为负，表示去掉发现之后准确率下降。",
        "",
        f"告知新类数减去基线：六数据集平均 {oracle_acc[0]:+.4f}，振动 {oracle_acc[1]:+.4f}。新类准确率的差是六数据集平均 {oracle_new[0]:+.4f}，振动 {oracle_new[1]:+.4f}。差接近 0，表示轮廓系数选出的类数和直接告知新类数接近；差为正，表示告知类数更高。",
        "",
        f"不用记忆减去基线：六数据集平均 {memory_acc[0]:+.4f}，振动 {memory_acc[1]:+.4f}。差为负，表示拿掉历史记忆之后准确率下降。",
        "",
        f"固定配额减去基线：六数据集平均 {quota_acc[0]:+.4f}，振动 {quota_acc[1]:+.4f}。差为负，表示不再按头数重分配额之后准确率下降。",
        "",
        f"不做确认减去基线：六数据集平均 {confirm_acc[0]:+.4f}，振动 {confirm_acc[1]:+.4f}。差为负，表示留下全部伪标签并且不关头之后准确率下降。",
        "",
    ])
    OUT.write_text("\n".join(parts), encoding="utf-8")
    print(f"wrote {OUT.name}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
