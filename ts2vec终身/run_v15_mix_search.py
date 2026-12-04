"""Coordinate search for one shared v15 config on the seed-2026 mixed split.

The six-dataset mean of session accuracies picks the value on each axis.
A tie keeps the earlier value, which is the current v15 setting.
Finished dataset files are skipped. This does not rewrite the seed-0 rerun.
"""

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
from mix20_baselines.split_mix import SEED, assert_split, build_indices  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "runs" / "v15_mix2026"
REPORT = HERE / "结果_v15_mix2026.md"
DATASETS = [
    "DSA",
    "Vibration",
    "CharacterTrajectories",
    "SwedishLeaf",
    "GestureMidAirD1",
    "Fungi",
]
M_MAX = {
    "Fungi": 4,
    "GestureMidAirD1": 6,
    "SwedishLeaf": 3,
    "CharacterTrajectories": 4,
    "DSA": 4,
    "Vibration": 4,
}
SHAPES = {
    "Fungi": (1, 201),
    "GestureMidAirD1": (1, 360),
    "SwedishLeaf": (1, 128),
    "CharacterTrajectories": (3, 119),
    "DSA": (45, 125),
    "Vibration": (1, 1024),
}
BASE = {
    "sil_floor": 0.25,
    "depth": 10,
    "m_max_mode": "protocol",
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
    "seed": SEED,
    "chunk": 32,
    "joint_step": True,
    "probe": True,
    "align": False,
    "bisect": False,
    "orthogonal": True,
    "stable_k": False,
}
AXES = [
    ("sil_floor", [0.25, 0.18, 0.10]),
    ("depth", [10, 7]),
    ("m_max_mode", ["protocol", "8"]),
    ("k_rule", ["max", "margin"]),
    ("min_register", [5, 3]),
]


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


def _oom(exc: BaseException) -> bool:
    return "out of memory" in str(exc).lower()


def config_name(spec: dict) -> str:
    sil = f"{float(spec['sil_floor']):.2f}".replace(".", "p")
    mode = "proto" if spec["m_max_mode"] == "protocol" else "m8"
    return f"sil{sil}_d{int(spec['depth'])}_{mode}_k{spec['k_rule']}_r{int(spec['min_register'])}"


def _knobs(spec: dict) -> dict:
    return {key: _plain(spec[key]) for key in BASE}


def _sessions(name: str, x: np.ndarray, y: np.ndarray) -> list[dict]:
    split = build_indices(name, y, SEED)
    assert_split(split)
    sessions = []
    for packet in split.packets:
        test_idx = split.cumulative_test(packet.session)
        sessions.append(
            {
                "classes": list(packet.classes),
                "train_x": x[packet.train_idx],
                "train_y": y[packet.train_idx],
                "test_x": x[test_idx],
                "test_y": y[test_idx],
            }
        )
    return sessions


def _fit(spec: dict, name: str, sessions: list[dict]) -> dict:
    batch = 128
    while True:
        cfg = {key: value for key, value in spec.items() if key != "m_max_mode"}
        cfg.update(
            {
                "dataset": name,
                "version": "v15-mix2026",
                "sessions": sessions,
                "m_max": 8 if spec["m_max_mode"] == "8" else M_MAX[name],
                "batch_size": batch,
                "seed": SEED,
                "depth": int(spec["depth"]),
            }
        )
        print(
            f"{config_name(spec)} {name} batch {batch} m_max {cfg['m_max']} "
            f"sil {cfg['sil_floor']} depth {cfg['depth']}",
            flush=True,
        )
        try:
            torch.manual_seed(SEED)
            result, _state = run_lifelong(cfg, None)
            result["batch_size"] = batch
            return result
        except RuntimeError as exc:
            if not _oom(exc) or batch <= 2:
                raise
            print(f"{config_name(spec)} {name} OOM at batch {batch}", flush=True)
            batch //= 2
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def run_dataset(spec: dict, name: str) -> dict:
    folder = OUT_DIR / config_name(spec)
    destination = folder / f"{name}.json"
    if destination.is_file():
        print(f"skip finished {config_name(spec)} {name}", flush=True)
        return json.loads(destination.read_text(encoding="utf-8"))
    x, y = load_dataset(name)
    if tuple(x.shape[1:]) != SHAPES[name]:
        raise RuntimeError(f"{name} 形状是 {tuple(x.shape[1:])}")
    sessions = _sessions(name, x, y)
    sizes = [len(session["classes"]) for session in sessions]
    if spec["m_max_mode"] == "protocol" and max(sizes) != M_MAX[name]:
        raise RuntimeError(f"{name} m_max 是 {max(sizes)}")
    for index, session in enumerate(sessions):
        print(
            f"{name} s{index} classes={session['classes']} "
            f"train={len(session['train_y'])} test={len(session['test_y'])}",
            flush=True,
        )
    result = _fit(spec, name, sessions)
    result.update(
        {
            "split": "mix2026",
            "seed": SEED,
            "config": config_name(spec),
            "knobs": _knobs(spec),
            "sil_floor": float(spec["sil_floor"]),
            "depth": int(spec["depth"]),
            "m_max_mode": spec["m_max_mode"],
        }
    )
    folder.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(_plain(result), ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(destination)
    accuracies = [row["score"]["accuracy"] for row in result["sessions"]]
    print(
        f"ready {config_name(spec)} {name} "
        + " ".join(f"{value:.4f}" for value in accuracies)
        + f" avg {result['mean_accuracy']:.4f}",
        flush=True,
    )
    return json.loads(destination.read_text(encoding="utf-8"))


def _detail(spec: dict) -> dict:
    saved = [run_dataset(spec, name) for name in DATASETS]
    datasets = {}
    for name, result in zip(DATASETS, saved):
        datasets[name] = {
            "mean_accuracy": float(result["mean_accuracy"]),
            "sessions": [float(row["score"]["accuracy"]) for row in result["sessions"]],
            "registered_new": [int(row["registered_new"]) for row in result["sessions"]],
            "k": [None if row["k"] is None else int(row["k"]) for row in result["sessions"]],
            "batch_size": int(result.get("batch_size", 128)),
        }
    six_mean = float(np.mean([datasets[name]["mean_accuracy"] for name in DATASETS]))
    detail = {"config": config_name(spec), "knobs": _knobs(spec), "six_mean": six_mean, "datasets": datasets}
    print(f"trial {detail['config']} six {six_mean:.4f}", flush=True)
    return detail


def render_report(best: dict) -> str:
    knobs = best["knobs"]
    lines = [
        "# V15 在种子 2026 混合划分上的搜索",
        "",
        "六个数据集共用一套参数。分数是五个会话准确率的不加权平均，六套平均再对六个数据集不加权。",
        "平分时留下更接近原来 V15 的取值。类别数上限是搜索上界，没有把到达包里的真实类别数传进估计器。",
        "",
        "## 选中的参数",
        "",
        f"- 配置：{best['config']}",
        f"- 轮廓下限：{knobs['sil_floor']}",
        f"- 深度：{knobs['depth']}",
        f"- 类别数上限：{knobs['m_max_mode']}",
        f"- k_rule：{knobs['k_rule']}",
        f"- min_register：{knobs['min_register']}",
        f"- 六套平均：{best['six_mean']:.4f}",
        "",
        "## 六个数据集",
        "",
        "| 数据集 | 会话0 | 会话1 | 会话2 | 会话3 | 会话4 | 平均 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in DATASETS:
        item = best["datasets"][name]
        cells = " | ".join(f"{value:.4f}" for value in item["sessions"])
        lines.append(f"| {name} | {cells} | {item['mean_accuracy']:.4f} |")
    lines.extend(
        [
            f"| 六套平均 |  |  |  |  |  | {best['six_mean']:.4f} |",
            "",
            "## 每次尝试的六套平均",
            "",
            "| 配置 | 六套平均 |",
            "| --- | ---: |",
        ]
    )
    for trial in best["trials"]:
        lines.append(f"| {trial['config']} | {trial['six_mean']:.4f} |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    if SEED != 2026:
        raise RuntimeError(f"split seed 是 {SEED}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("datasets " + ", ".join(DATASETS), flush=True)
    print(f"split mix seed {SEED}", flush=True)
    current = dict(BASE)
    trials = []
    seen = {}
    for key, values in AXES:
        best_value = current[key]
        best_score = None
        for value in values:
            trial_spec = dict(current)
            trial_spec[key] = value
            name = config_name(trial_spec)
            if name not in seen:
                seen[name] = _detail(trial_spec)
                trials.append(seen[name])
                (OUT_DIR / "trials.json").write_text(
                    json.dumps(_plain(trials), ensure_ascii=False, indent=2), encoding="utf-8"
                )
            detail = seen[name]
            if best_score is None or detail["six_mean"] > best_score:
                best_score = detail["six_mean"]
                best_value = value
        current[key] = best_value
        print(f"axis {key} keep {best_value} six {best_score:.4f}", flush=True)
    winner = seen[config_name(current)]
    best = {
        "split": "mix2026",
        "seed": SEED,
        "config": winner["config"],
        "knobs": winner["knobs"],
        "six_mean": winner["six_mean"],
        "datasets": winner["datasets"],
        "trials": [{"config": item["config"], "knobs": item["knobs"], "six_mean": item["six_mean"]} for item in trials],
    }
    (OUT_DIR / "best.json").write_text(json.dumps(_plain(best), ensure_ascii=False, indent=2), encoding="utf-8")
    REPORT.write_text(render_report(best), encoding="utf-8")
    print(f"best {best['config']} six {best['six_mean']:.4f}", flush=True)
    print("search finished", flush=True)


if __name__ == "__main__":
    main()
