"""Formal lifelong run: six datasets, five seeds, one joint match per test packet.

Memory is fixed at 250. The split seed and the model seed are the same value.
Test indices never enter a train pool, and session accuracies are checked
against a second joint Hungarian match before anything is written.
"""

from __future__ import annotations

import argparse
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
from loop import run_lifelong, seed_everything  # noqa: E402
from metrics import joint_accuracies  # noqa: E402
from mix20_baselines.split_mix import build_indices, intersection_counts  # noqa: E402

HERE = Path(__file__).resolve().parent
DATASETS = [
    "Vibration",
    "DSA",
    "CharacterTrajectories",
    "SwedishLeaf",
    "GestureMidAirD1",
    "Fungi",
]
DEFAULT_SEEDS = [2022, 2023, 2024, 2025, 2026]
MEMORY_SLOTS = 250
SHAPES = {
    "Fungi": (1, 201),
    "GestureMidAirD1": (1, 360),
    "SwedishLeaf": (1, 128),
    "CharacterTrajectories": (3, 119),
    "DSA": (45, 125),
    "Vibration": (1, 1024),
}
ARRAY_KEYS = ("test_y", "test_pred", "arrival_y", "arrival_cluster", "arrival_pred")
KNOBS = {
    "sil_floor": 0.1,
    "depth": 10,
    "k_rule": "max",
    "proto_coef": 0.0,
    "epochs_s0": 40,
    "epochs_s1": 30,
    "min_register": 5,
    "arrival_steps": 0,
    "head_init": "random",
    "memory_old_only": False,
    "batch_size": 128,
    "chunk": 32,
    "joint_step": True,
    "probe": True,
    "align": False,
    "bisect": False,
    "orthogonal": True,
    "stable_k": False,
    "peak_curve": True,
    "cluster_peak_only": False,
    "tight_clusters": False,
    "occupy_mode": "label",
    "curve_scale": 1.0,
    "m_max": 8,
    "save_predictions": True,
    "memory_slots": MEMORY_SLOTS,
}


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
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    return value


def _check_split(split) -> None:
    crossings = intersection_counts(split)
    bad = {key: value for key, value in crossings.items() if value != 0}
    if bad:
        raise RuntimeError(f"{split.name} intersections {bad}")
    train_ids = [int(i) for packet in split.packets for i in packet.train_idx]
    if len(train_ids) != len(set(train_ids)):
        raise RuntimeError(f"{split.name} duplicated train index")
    test_ids = {int(i) for i in split.test_idx}
    if set(train_ids) & test_ids:
        raise RuntimeError(f"{split.name} train index in test")


def _sessions(name: str, x: np.ndarray, y: np.ndarray, seed: int) -> list[dict]:
    seed_everything(seed)
    split = build_indices(name, y, seed)
    _check_split(split)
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


def _check_joint(result: dict) -> None:
    seen: list[int] = []
    for row in result["sessions"]:
        if "test_y" not in row or "test_pred" not in row:
            raise RuntimeError(f"session {row.get('session')} has no saved predictions")
        new_labels = [int(value) for value in row["classes"]]
        score, _head = joint_accuracies(
            np.asarray(row["test_y"]),
            np.asarray(row["test_pred"]),
            np.asarray(seen, dtype=np.int64),
            np.asarray(new_labels, dtype=np.int64),
        )
        stored = float(row["score"]["accuracy"])
        fresh = float(score["accuracy"])
        if not np.isfinite(stored) or not np.isfinite(fresh) or abs(stored - fresh) > 1e-12:
            raise RuntimeError(
                f"session {row.get('session')} joint accuracy {fresh} != stored {stored}"
            )
        seen.extend(new_labels)


def _destination(name: str, seed: int, out_dir: Path) -> Path:
    return out_dir / f"s{seed}" / f"m{MEMORY_SLOTS}" / f"{name}.json"


def _pred_path(out: Path, gated: bool) -> Path:
    if gated:
        return out.with_name(f"{out.stem}_pred.npz")
    return out.with_name("pred.npz")


def _write_predictions(result: dict, out: Path, gated: bool) -> None:
    payload = {}
    for row in result["sessions"]:
        session = int(row["session"])
        for key in ARRAY_KEYS:
            payload[f"s{session}_{key}"] = np.asarray(row.pop(key), dtype=np.int64)
        if "arrival_gate" in row:
            payload[f"s{session}_arrival_gate"] = np.asarray(row.pop("arrival_gate"), dtype=np.int64)
    pred_path = _pred_path(out, gated)
    temporary = pred_path.with_suffix(".writing.npz")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **payload)
    temporary.replace(pred_path)


def _as_bool(value) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes"}
    return bool(value)


def _check_persist() -> None:
    missing = []
    for seed in DEFAULT_SEEDS:
        for name in DATASETS:
            path = HERE / "runs" / "persist" / f"s{seed}" / f"m{MEMORY_SLOTS}" / f"{name}.json"
            if not path.is_file():
                missing.append(str(path))
                continue
            payload = json.loads(path.read_text(encoding="utf-8"))
            sessions = payload.get("sessions") or []
            problems = []
            if payload.get("dataset") != name:
                problems.append("dataset")
            if int(payload.get("seed", -1)) != int(seed):
                problems.append("seed")
            if payload.get("split") != f"mix{seed}":
                problems.append("split")
            if _as_bool(payload.get("probe", True)):
                problems.append("probe")
            if not _as_bool(payload.get("peak_curve", False)):
                problems.append("peak_curve")
            if int(payload.get("memory_slots", -1)) != MEMORY_SLOTS:
                problems.append("memory_slots")
            if int(payload.get("m_max", -1)) != 8:
                problems.append("m_max")
            if payload.get("scoring") != "joint":
                problems.append("scoring")
            if len(sessions) != 5:
                problems.append("sessions")
            if not np.isfinite(float(payload.get("mean_accuracy", float("nan")))):
                problems.append("mean_accuracy")
            if not sessions or int(sessions[0].get("registered_new", -1)) != 0:
                problems.append("registered_new")
            if problems:
                raise RuntimeError(f"{path} 与持久编码器基线不一致: {', '.join(problems)}")
    if missing:
        raise RuntimeError("缺少基线 json: " + "; ".join(missing))


def _gate_complete(out: Path, pred_path: Path, gate: str) -> str:
    if not out.is_file() or not pred_path.is_file():
        return "缺少 json 或预测文件"
    try:
        payload = json.loads(out.read_text(encoding="utf-8"))
        with np.load(pred_path) as store:
            arrays = {key: np.asarray(store[key]) for key in store.files}
    except Exception as exc:
        return f"文件打不开 {exc}"
    if str(payload.get("gate")) != gate or _as_bool(payload.get("probe", True)) or not _as_bool(payload.get("peak_curve", False)):
        return "门控或探针开关不对"
    expected = {
        "orthogonal": True,
        "orthogonal_each_step": True,
        "sample_ce": False,
        "mes_mode": "far",
        "memory_slots": 250,
        "m_max": 8,
        "scoring": "joint",
        "sil_floor": 0.1,
        "min_register": 5,
        "head_init": "random",
        "joint_step": True,
        "epochs_s0": 40,
        "epochs_s1": 30,
        "curve_scale": 1.0,
        "occupy_mode": "label",
        "k_rule": "max",
        "arrival_steps": 0,
    }
    for key, value in expected.items():
        if key not in payload:
            return f"json 缺少 {key}"
        got = payload.get(key)
        if isinstance(value, bool):
            if _as_bool(got) != value:
                return f"{key} 不是 {value}"
        elif isinstance(value, float):
            if not np.isfinite(float(got)) or abs(float(got) - value) > 1e-12:
                return f"{key} 不是 {value}"
        elif isinstance(value, int) and not isinstance(value, bool):
            if int(got) != value:
                return f"{key} 不是 {value}"
        elif got != value:
            return f"{key} 不是 {value}"
    required = (
        "orthogonal", "orthogonal_each_step", "sample_ce", "mes_mode", "memory_slots", "m_max",
        "scoring", "sil_floor", "min_register", "head_init", "joint_step", "epochs_s0", "epochs_s1",
        "curve_scale", "occupy_mode", "k_rule", "arrival_steps",
    )
    if any(key not in payload for key in required):
        return "json 缺少开关"
    sessions = payload.get("sessions") or []
    if len(sessions) != 5:
        return "会话数不是 5"
    seen: list[int] = []
    for row in sessions:
        session = int(row["session"])
        for key in ARRAY_KEYS:
            name = f"s{session}_{key}"
            if name not in arrays or arrays[name].size == 0 or not np.issubdtype(arrays[name].dtype, np.integer):
                return f"{name} 缺失或为空"
            if key.startswith("test") and arrays[name].shape[0] != int(row["score"]["n_test"]):
                return f"{name} 长度与 n_test 不一致"
        test_y = arrays[f"s{session}_test_y"]
        test_pred = arrays[f"s{session}_test_pred"]
        if test_y.shape[0] != test_pred.shape[0]:
            return f"s{session} 测试预测长度不一致"
        score, _head = joint_accuracies(
            test_y, test_pred, np.asarray(seen, dtype=np.int64), np.asarray(row["classes"], dtype=np.int64),
        )
        if abs(float(score["accuracy"]) - float(row["score"]["accuracy"])) > 1e-12:
            return f"s{session} 联合配对对不上"
        if session == 0:
            seen.extend(int(value) for value in row["classes"])
            continue
        gate_name = f"s{session}_arrival_gate"
        if gate_name not in arrays:
            return f"{gate_name} 缺失"
        arrival_y = arrays[f"s{session}_arrival_y"]
        arrival_gate = arrays[gate_name]
        if arrival_y.shape[0] != arrival_gate.shape[0] or arrival_y.shape[0] == 0:
            return f"s{session} 到达数组长度不一致"
        legal = {int(value) for value in row.get("legal_targets") or []}
        if not legal or any(int(value) not in legal for value in arrival_gate.tolist()):
            return f"s{session} 目标不在合法集合"
        n_old = int(row["n_old"])
        is_old = np.isin(arrival_y, np.asarray(seen, dtype=np.int64))
        is_new = np.isin(arrival_y, np.asarray(row["classes"], dtype=np.int64))
        if int(is_old.sum() + is_new.sum()) != len(arrival_y) or bool(np.any(is_old & is_new)):
            return f"s{session} 新旧窗口没有分开"

        def parts(mask: np.ndarray) -> tuple[int, int, int]:
            chosen = arrival_gate[mask]
            return (
                int(np.sum((chosen >= 0) & (chosen < n_old))),
                int(np.sum(chosen >= n_old)),
                int(np.sum(chosen < 0)),
            )

        old_parts = parts(is_old)
        new_parts = parts(is_new)
        expected = (
            int(row["n_old_recycled"]), int(row["n_old_to_new"]), int(row["n_old_unlabeled"]),
            int(row["n_new_swallowed"]), int(row["n_new_to_new"]), int(row["n_new_unlabeled"]),
        )
        if old_parts + new_parts != expected:
            return f"s{session} 三项计数与预测文件不一致"
        if sum(old_parts) != int(is_old.sum()) or sum(new_parts) != int(is_new.sum()):
            return f"s{session} 三项之和不等于窗口数"
        seen.extend(int(value) for value in row["classes"])
    return ""


def _run_one(name: str, sessions: list[dict], seed: int, probe: bool, out_dir: Path, overlay: dict) -> None:
    out = _destination(name, seed, out_dir)
    gated = bool(overlay.get("gate"))
    pred_path = _pred_path(out, gated)
    if out.is_file() and pred_path.is_file():
        if not gated:
            print(f"skip finished {name} seed {seed}", flush=True)
            return
        reason = _gate_complete(out, pred_path, str(overlay["gate"]))
        if not reason:
            print(f"skip finished {name} seed {seed}", flush=True)
            return
        print(f"rerun incomplete {name} seed {seed}: {reason}", flush=True)
        out.unlink(missing_ok=True)
        pred_path.unlink(missing_ok=True)
    batch = int(KNOBS["batch_size"])
    while True:
        cfg = dict(KNOBS)
        cfg.update(
            {
                "dataset": name,
                "version": "formal",
                "sessions": sessions,
                "batch_size": batch,
                "seed": seed,
                "probe": probe,
                **overlay,
            }
        )
        print(f"{name} seed {seed} memory {MEMORY_SLOTS} batch {batch}", flush=True)
        try:
            seed_everything(seed)
            result, _state = run_lifelong(cfg, None)
            break
        except RuntimeError as exc:
            text = str(exc).lower()
            if ("out of memory" not in text and "memory allocation" not in text) or batch <= 2:
                raise
            print(f"{name} seed {seed} OOM at batch {batch}", flush=True)
            batch //= 2
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    result.update(
        {
            "split": f"mix{seed}",
            "seed": seed,
            "memory_slots": MEMORY_SLOTS,
            "scoring": "joint",
            "peak_curve": bool(cfg["peak_curve"]),
            "probe": probe,
            "orthogonal": bool(cfg["orthogonal"]),
            "orthogonal_each_step": bool(cfg.get("orthogonal_each_step", True)),
            "sample_ce": bool(cfg.get("sample_ce", False)),
            "mes_mode": str(cfg.get("mes_mode", "far")),
            "batch_size": batch,
            "gate": str(cfg.get("gate") or ""),
            "sil_floor": float(cfg["sil_floor"]),
            "min_register": int(cfg["min_register"]),
            "head_init": str(cfg["head_init"]),
            "joint_step": bool(cfg["joint_step"]),
            "epochs_s0": int(cfg["epochs_s0"]),
            "epochs_s1": int(cfg["epochs_s1"]),
            "curve_scale": float(cfg["curve_scale"]),
            "occupy_mode": str(cfg["occupy_mode"]),
            "k_rule": str(cfg["k_rule"]),
            "arrival_steps": int(cfg["arrival_steps"]),
            "m_max": int(cfg["m_max"]),
            "no_discover": bool(cfg.get("no_discover", False)),
            "oracle_k": bool(cfg.get("oracle_k", False)),
            "no_memory": bool(cfg.get("no_memory", False)),
            "static_quota": bool(cfg.get("static_quota", False)),
            "no_confirm": bool(cfg.get("no_confirm", False)),
        }
    )
    _check_joint(result)
    out.parent.mkdir(parents=True, exist_ok=True)
    _write_predictions(result, out, gated)
    temporary = out.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(_plain(result), ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(out)
    accuracies = [float(row["score"]["accuracy"]) for row in result["sessions"]]
    print(
        f"ready {name} seed {seed} "
        + " ".join(f"{value:.4f}" for value in accuracies)
        + f" avg {float(result['mean_accuracy']):.4f}",
        flush=True,
    )


def _parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Formal lifelong run on six datasets.")
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS, metavar="SEED")
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    parser.add_argument("--no-probe", action="store_true", help="Cluster with the persistent encoder instead of a disposable probe.")
    parser.add_argument(
        "--ablation",
        choices=(
            "no_peak", "no_orthogonal", "orthogonal_init", "sample_ce", "mes_near", "mes_random",
            "no_discover", "oracle_k", "no_memory", "static_quota", "no_confirm",
        ),
    )
    parser.add_argument("--gate", choices=("cosine", "center", "knn", "seeded"))
    return parser.parse_args(argv)


def _ablation(name: str | None) -> tuple[bool, Path, dict]:
    if name is None:
        return True, HERE / "runs" / "formal", {}
    overlay = {
        "no_peak": {"peak_curve": False},
        "no_orthogonal": {"orthogonal": False},
        "orthogonal_init": {"orthogonal_each_step": False},
        "sample_ce": {"sample_ce": True},
        "mes_near": {"mes_mode": "near"},
        "mes_random": {"mes_mode": "random"},
        "no_discover": {"no_discover": True},
        "oracle_k": {"oracle_k": True},
        "no_memory": {"no_memory": True},
        "static_quota": {"static_quota": True},
        "no_confirm": {"no_confirm": True},
    }[name]
    return False, HERE / "runs" / name, overlay


def main(argv: list[str] | None = None) -> None:
    args = _parse(argv)
    seeds = [int(seed) for seed in args.seeds]
    if len(seeds) < 1 or len(set(seeds)) != len(seeds):
        raise RuntimeError(f"种子至少 1 颗且不能重复，得到 {seeds}")
    if args.gate and args.ablation:
        raise RuntimeError("门控不能和消融一起开")
    if args.gate:
        _check_persist()
        probe = False
        out_dir = HERE / "runs" / f"gate_{args.gate}"
        overlay = {"gate": args.gate, "probe": False, "peak_curve": True}
    elif args.ablation:
        probe, out_dir, overlay = _ablation(args.ablation)
    else:
        probe = not args.no_probe
        out_dir = HERE / "runs" / ("formal" if probe else "persist")
        overlay = {}
    print(
        f"datasets {', '.join(args.datasets)} seeds {seeds} memory {MEMORY_SLOTS} "
        f"probe {probe} out {out_dir.name} {overlay}",
        flush=True,
    )
    for name in args.datasets:
        x, y = load_dataset(name)
        if tuple(x.shape[1:]) != SHAPES[name]:
            raise RuntimeError(f"{name} 形状是 {tuple(x.shape[1:])}")
        for seed in seeds:
            sessions = _sessions(name, x, y, seed)
            for index, session in enumerate(sessions):
                print(
                    f"{name} seed {seed} s{index} classes={session['classes']} "
                    f"train={len(session['train_y'])} test={len(session['test_y'])}",
                    flush=True,
                )
            _run_one(name, sessions, seed, probe, out_dir, overlay)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    print("formal run finished", flush=True)


if __name__ == "__main__":
    main()
