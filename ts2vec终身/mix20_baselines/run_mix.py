"""Train PromptCCD, IGCD-u, NCD-DLT and OpenGCD on the seed-2026 mixed split.

A finished dataset archive is not trained again. If the GPU runs out of memory,
only that method's batch size is lowered and the unfinished dataset is repeated.
"""

from __future__ import annotations

import gc
import json
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OPEN = HERE.parents[1]
TASK = OPEN.parent / "sysbaseline" / "task-sys"
sys.path.insert(0, str(OPEN))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(TASK))

from cluster_bench.datautil import load_dataset
from mix20_baselines.split_mix import (
    SEED,
    assert_split,
    build_indices,
    flatten_windows,
    intersection_counts,
    raster_rows,
    session0_stats,
)
from task_sys.methods.igcd import IGCD
from task_sys.methods.ncddlt import NCDDLT
from task_sys.methods.opengcd import OpenGCD
from task_sys.methods.promptccd import PromptCCD
from task_sys.metrics import align_predictions

RUNS = HERE.parent / "runs_mix20_baselines"
SPLIT_DIR = RUNS / "split"
DONE_DIR = RUNS / "done"
# Finished datasets stay in the list so a restart skips them. DSA is the supplemental set.
JOBS = [
    ("promptccd", "Vibration"),
    ("ncddlt", "CharacterTrajectories"),
    ("igcd", "CharacterTrajectories"),
    ("opengcd", "CharacterTrajectories"),
    ("ncddlt", "Vibration"),
    ("igcd", "Vibration"),
    ("opengcd", "Vibration"),
    ("ncddlt", "SwedishLeaf"),
    ("igcd", "SwedishLeaf"),
    ("opengcd", "SwedishLeaf"),
    ("ncddlt", "GestureMidAirD1"),
    ("igcd", "GestureMidAirD1"),
    ("opengcd", "GestureMidAirD1"),
    ("ncddlt", "Fungi"),
    ("igcd", "Fungi"),
    ("opengcd", "Fungi"),
    ("promptccd", "DSA"),
    ("ncddlt", "DSA"),
    ("igcd", "DSA"),
    ("opengcd", "DSA"),
]
DATASETS = list(dict.fromkeys(dataset for _, dataset in JOBS))
SIDES = {
    "Fungi": 15,
    "GestureMidAirD1": 19,
    "SwedishLeaf": 12,
    "CharacterTrajectories": 19,
    "DSA": 75,
    "Vibration": 32,
}
PLAN_EPOCHS = {
    "promptccd": (40, 20),
    "igcd": (30, 12),
    "ncddlt": (20, 8),
    "opengcd": (30, 30),
}
PLAN_LR = {"promptccd": 0.1, "igcd": 0.03, "ncddlt": 0.01, "opengcd": 1e-3}


def _batch_file(method: str) -> Path:
    path = RUNS / method / "batch.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def current_batch(method: str) -> int:
    path = _batch_file(method)
    if path.exists():
        return int(json.loads(path.read_text(encoding="utf-8"))["batch_size"])
    return 128


def store_batch(method: str, batch: int, reason: str) -> None:
    _batch_file(method).write_text(
        json.dumps({"batch_size": int(batch), "reason": reason}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"{method} batch_size={batch} ({reason})", flush=True)


def _make(method: str, batch: int):
    if method == "promptccd":
        model = PromptCCD(epochs=PLAN_EPOCHS[method][0], batch_size=batch, seed=SEED)
        model.warmup_epochs = 8
        model.gmm_every = 5
        model.process_log = []

        def hook(epoch, loss, lr, n_components, _model=model):
            _model.process_log.append(
                {
                    "epoch": int(epoch),
                    "loss": float(loss),
                    "lr": float(lr),
                    "gmm_components": int(n_components),
                }
            )

        model.epoch_hook = hook
        return model
    if method == "igcd":
        return IGCD(epochs=PLAN_EPOCHS[method][0], batch_size=batch, lr=0.03, seed=SEED, encoder="resnet18")
    if method == "ncddlt":
        return NCDDLT(init_epochs=20, epochs=8, batch_size=batch, lr=0.01, seed=SEED)
    if method == "opengcd":
        return OpenGCD(head_epochs=30, batch_size=batch, seed=SEED)
    raise KeyError(method)


def _set_later_epochs(method: str, model) -> None:
    later = PLAN_EPOCHS[method][1]
    if method == "promptccd":
        model.epochs = later
        model.warmup_epochs = 4
    elif method == "igcd":
        model.epochs = later


def _replay_count(model) -> int:
    for name in ("ex_y", "memory_y"):
        value = getattr(model, name, None)
        if value is not None:
            return int(len(value))
    return 0


def _take_log(model) -> list[dict]:
    rows = [dict(row) for row in getattr(model, "process_log", [])]
    log = getattr(model, "process_log", None)
    if log is not None:
        log.clear()
    return rows


def _search(model) -> dict:
    found = dict(getattr(model, "last_search", {}) or {})
    if getattr(model, "components", None):
        found.setdefault("gmm_components", int(model.components))
    return found


def _apply_locked(y_true, y_pred, oracle: set[int], locked: dict[int, int]) -> np.ndarray:
    mapped = np.empty(len(y_true), dtype=np.int64)
    for i, (true_id, pred_id) in enumerate(zip(y_true, y_pred)):
        true_id = int(true_id)
        pred_id = int(pred_id)
        mapped[i] = pred_id if true_id in oracle else int(locked.get(pred_id, -1))
    return mapped


def _save_split(name: str, split, crossings: dict[str, int]) -> None:
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "y": split.y.astype(np.int64),
        "test_idx": split.test_idx.astype(np.int64),
        "mean": split.mean.astype(np.float32),
        "std": split.std.astype(np.float32),
    }
    meta_packets = []
    for packet in split.packets:
        payload[f"train_{packet.session}"] = packet.train_idx.astype(np.int64)
        payload[f"new_{packet.session}"] = packet.new_idx.astype(np.int64)
        payload[f"old_{packet.session}"] = packet.old_idx.astype(np.int64)
        meta_packets.append(
            {
                "session": packet.session,
                "classes": packet.classes,
                "n_new": int(len(packet.new_idx)),
                "n_old": int(len(packet.old_idx)),
                "old_classes": sorted({int(split.y[i]) for i in packet.old_idx}),
                "n_test": int(len(split.cumulative_test(packet.session))),
            }
        )
    np.savez_compressed(SPLIT_DIR / f"{name}.npz", **payload)
    (SPLIT_DIR / f"{name}.json").write_text(
        json.dumps({"seed": SEED, "crossings": crossings, "packets": meta_packets}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def prepare() -> dict[str, dict]:
    prepared = {}
    for name in DATASETS:
        print(f"prepare {name}", flush=True)
        x, y = load_dataset(name)
        split = build_indices(name, y, SEED)
        flat = flatten_windows(x)
        side = int(np.ceil(np.sqrt(flat.shape[1])))
        if side != SIDES[name]:
            raise RuntimeError(f"{name} square side {side} != {SIDES[name]}")
        split.mean, split.std = session0_stats(flat, split.packets[0].train_idx)
        crossings = assert_split(split)
        if any(crossings.values()):
            raise RuntimeError(f"{name} train/test intersection {crossings}")
        _save_split(name, split, crossings)
        prepared[name] = {"flat": flat, "split": split, "crossings": intersection_counts(split)}
        print(
            f"{name} side={side} train={sum(len(p.train_idx) for p in split.packets)} crossings=0",
            flush=True,
        )
    return prepared


def _done_marker(method: str, dataset: str) -> Path:
    return DONE_DIR / method / f"{dataset}.json"


def _finished(method: str, dataset: str) -> bool:
    if _done_marker(method, dataset).exists():
        return True
    folder = RUNS / method / dataset
    return all((folder / f"s{session}.npz").exists() for session in range(5)) and (folder / "process.json").exists()


def _gpu_name() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return str(torch.cuda.get_device_name(0))
    except Exception:
        pass
    return "cpu"


def _run_config(method: str, batch: int, init_name: str, gpu: str) -> dict:
    config = {
        "seed": SEED,
        "method": method,
        "dataset_order": "longest-first",
        "epochs_session0": PLAN_EPOCHS[method][0],
        "epochs_later": PLAN_EPOCHS[method][1],
        "lr": PLAN_LR[method],
        "batch_size": int(batch),
        "optimizer": "Adam" if method == "opengcd" else "SGD",
        "gpu": gpu,
        "init": init_name,
    }
    if method == "promptccd":
        config.update(
            {
                "encoder": "dino_vitb16",
                "warmup_session0": 8,
                "warmup_later": 4,
                "gmm_every": 5,
                "init": "dino_vitb16",
            }
        )
    elif method == "igcd":
        config.update({"encoder": "resnet18", "init": init_name or "moco_v2"})
    elif method == "ncddlt":
        config.update({"encoder": "dino_vitb16", "init_epochs": 20, "later_epochs": 8, "init": "dino_vitb16"})
    elif method == "opengcd":
        config.update({"encoder": "dino_vitb16_frozen", "head_epochs": 30, "init": "dino_vitb16_frozen"})
    return config


def _write_result_md(folder: Path, record: dict) -> None:
    config = record["config"]
    lines = [
        f"# {record['method']} / {record['dataset']}",
        "",
        f"- 种子：{config['seed']}",
        f"- GPU：{config['gpu']}",
        f"- 编码器：{config.get('encoder', '')}",
        f"- 初始化：{config.get('init', '')}",
        f"- 优化器：{config['optimizer']}",
        f"- 学习率：{config['lr']}",
        f"- 批大小：{config['batch_size']}",
        f"- 会话 0 轮次：{config['epochs_session0']}",
        f"- 后续会话轮次：{config['epochs_later']}",
    ]
    if "warmup_session0" in config:
        lines.append(f"- warmup：会话 0 为 {config['warmup_session0']}，后续为 {config['warmup_later']}")
        lines.append(f"- GMM 间隔：{config['gmm_every']}")
    if "init_epochs" in config:
        lines.append(f"- 初始轮次：{config['init_epochs']}")
    if "head_epochs" in config:
        lines.append(f"- 分类头轮次：{config['head_epochs']}")
    lines.extend(["", "| 会话 | 训练秒 | 推理秒 |", "| ---: | ---: | ---: |"])
    train_sum = 0.0
    infer_sum = 0.0
    for row in record["sessions"]:
        train_s = float(row["train_s"])
        infer_s = float(row["infer_s"])
        train_sum += train_s
        infer_sum += infer_s
        lines.append(f"| {row['session']} | {train_s:.1f} | {infer_s:.1f} |")
    lines.append(f"| 合计 | {train_sum:.1f} | {infer_sum:.1f} |")
    lines.append("")
    (folder / "result.md").write_text("\n".join(lines), encoding="utf-8")


def _images_for(flat: np.ndarray, index: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return raster_rows(flat[np.asarray(index, dtype=np.int64)], mean, std)


def run_one(method: str, dataset: str, flat: np.ndarray, split, batch: int) -> None:
    folder = RUNS / method / dataset
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    model = _make(method, batch)
    if method == "promptccd":
        model.save_path = str(folder / "promptccd_store")
    oracle = set(split.packets[0].classes)
    locked: dict[int, int] = {}
    sessions_log = []
    registered_before = 0
    init_name = ""
    igcd_encoder = "resnet18"
    for packet in split.packets:
        if packet.session > 0:
            _set_later_epochs(method, model)
        train_images = _images_for(flat, packet.train_idx, split.mean, split.std)
        train_y = split.y[packet.train_idx]
        replay_before = _replay_count(model) if packet.session else 0
        print(
            f"{method} {dataset} s{packet.session} train={len(train_images)} batch={batch} "
            f"epochs={PLAN_EPOCHS[method][0 if packet.session == 0 else 1]}",
            flush=True,
        )
        started = time.perf_counter()
        if packet.session == 0:
            model.fit_s0(train_images, train_y)
            is_new = np.zeros((0,), dtype=bool)
            arrival_y = np.zeros((0,), dtype=np.int64)
            arrival_raw = np.zeros((0,), dtype=np.int64)
        else:
            result = model.step(train_images, 0)
            is_new = np.asarray(result.is_new, dtype=bool).reshape(-1)
            arrival_y = train_y.astype(np.int64)
            arrival_raw = np.asarray(model.predict(train_images), dtype=np.int64).reshape(-1)
        train_s = time.perf_counter() - started
        epoch_rows = _take_log(model)
        if method == "igcd" and packet.session == 0:
            init_name = str(getattr(model.backbone, "init_name", ""))
            igcd_encoder = str(getattr(model.backbone, "encoder_name", "resnet18"))
        del train_images
        test_idx = split.cumulative_test(packet.session)
        test_images = _images_for(flat, test_idx, split.mean, split.std)
        infer_started = time.perf_counter()
        pred_raw = np.asarray(model.predict(test_images), dtype=np.int64).reshape(-1)
        infer_s = time.perf_counter() - infer_started
        del test_images
        test_y = split.y[test_idx].astype(np.int64)
        pred_aligned, locked = align_predictions(test_y, pred_raw, oracle, locked)
        arrival_aligned = (
            np.zeros((0,), dtype=np.int64)
            if packet.session == 0
            else _apply_locked(arrival_y, arrival_raw, oracle, locked)
        )
        registered = int(model.n_registered())
        np.savez_compressed(
            folder / f"s{packet.session}.npz",
            test_y=test_y,
            pred_raw=pred_raw,
            pred_aligned=pred_aligned.astype(np.int64),
            arrival_y=arrival_y,
            arrival_pred=arrival_raw,
            arrival_aligned=arrival_aligned,
            is_new=is_new,
            train_s=np.float64(train_s),
            infer_s=np.float64(infer_s),
            n_registered=np.int64(registered),
            n_new_true=np.int64(len(packet.classes)),
        )
        sessions_log.append(
            {
                "session": packet.session,
                "planned_epochs": PLAN_EPOCHS[method][0 if packet.session == 0 else 1],
                "finished_epochs": len(epoch_rows),
                "arrival_n": int(len(packet.train_idx)),
                "replay_n": int(replay_before if packet.session else 0),
                "memory_n": _replay_count(model),
                "batch_size": int(min(batch, len(packet.train_idx))),
                "configured_batch": int(batch),
                "lr": PLAN_LR[method],
                "train_s": train_s,
                "infer_s": infer_s,
                "epochs": epoch_rows,
                "search": _search(model),
                "n_registered": registered,
                "delta_registered": int(registered - registered_before),
                "n_new_true": int(len(packet.classes)),
            }
        )
        registered_before = registered
        print(
            f"{method} {dataset} s{packet.session} done train_s={train_s:.1f} infer_s={infer_s:.1f} "
            f"registered={registered}",
            flush=True,
        )
        gc.collect()
    gpu = _gpu_name()
    config = _run_config(method, batch, init_name, gpu)
    if method == "igcd":
        config["encoder"] = igcd_encoder
    record = {
        "method": method,
        "dataset": dataset,
        "seed": SEED,
        "batch_size": batch,
        "lr": PLAN_LR[method],
        "init": config["init"],
        "gpu": gpu,
        "epochs_plan": list(PLAN_EPOCHS[method]),
        "config": config,
        "sessions": sessions_log,
    }
    (folder / "process.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_result_md(folder, record)
    store = folder / "promptccd_store"
    if store.exists():
        shutil.rmtree(store, ignore_errors=True)
    print(f"ready {method} {dataset}", flush=True)


def _oom(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "out of memory" in text or "cuda error" in text


def train_all(prepared: dict[str, dict]) -> None:
    for method, dataset in JOBS:
        if _finished(method, dataset):
            print(f"skip finished {method} {dataset}", flush=True)
            continue
        batch = current_batch(method)
        while batch >= 2:
            try:
                run_one(method, dataset, prepared[dataset]["flat"], prepared[dataset]["split"], batch)
                break
            except RuntimeError as exc:
                if not _oom(exc):
                    raise
                print(f"{method} {dataset} OOM at batch {batch}", flush=True)
                traceback.print_exc()
                batch = max(batch // 2, 1)
                if batch < 2:
                    raise RuntimeError(f"{method} still out of memory at batch 2") from exc
                store_batch(method, batch, f"oom on {dataset}")
                gc.collect()
                try:
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
        else:
            raise RuntimeError(f"{method} {dataset} did not finish")


def main() -> None:
    print("jobs " + ", ".join(f"{method}:{dataset}" for method, dataset in JOBS), flush=True)
    prepared = prepare()
    train_all(prepared)
    print("training finished", flush=True)


if __name__ == "__main__":
    main()
