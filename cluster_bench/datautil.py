"""TGCD datasets. CharacterTrajectories is local. The other five are downloaded on use."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TGCD = ROOT / "baseline_TGCD"
DATA = ROOT / "data"

DATASETS = {
    "CharacterTrajectories": {"classes": 20, "channels": 3, "length": 119, "n_unknown": 5},
    "DSA": {"classes": 19, "channels": 45, "length": 125, "n_unknown": 5},
    "SwedishLeaf": {"classes": 15, "channels": 1, "length": 128, "n_unknown": 4},
    "ShapesAll": {"classes": 60, "channels": 1, "length": 512, "n_unknown": 15},
    "GestureMidAirD1": {"classes": 26, "channels": 1, "length": 360, "n_unknown": 6},
    "Fungi": {"classes": 18, "channels": 1, "length": 201, "n_unknown": 4},
    "Vibration": {"classes": 20, "channels": 1, "length": 1024, "n_unknown": 5},
}

UCR_NAMES = {
    "SwedishLeaf": "SwedishLeaf",
    "ShapesAll": "ShapesAll",
    "GestureMidAirD1": "GestureMidAirD1",
    "Fungi": "Fungi",
}


def class_counts(y: np.ndarray) -> dict[str, int]:
    values, counts = np.unique(y, return_counts=True)
    return {str(int(v)): int(c) for v, c in zip(values, counts)}


def to_length(x: np.ndarray, length: int) -> np.ndarray:
    """Drop NaN padding, then linearly resample each channel to the Table 1 length."""
    array = np.asarray(x, dtype=np.float32)
    if array.ndim == 2:
        array = array[:, None, :]
    n, channels, current = array.shape
    if current == length and not np.isnan(array).any():
        return array
    target = np.linspace(0.0, 1.0, length, dtype=np.float32)
    out = np.empty((n, channels, length), dtype=np.float32)
    for i in range(n):
        for c in range(channels):
            series = array[i, c]
            valid = series[~np.isnan(series)]
            if len(valid) == 0:
                out[i, c] = 0.0
                continue
            if len(valid) == length and len(valid) == len(series):
                out[i, c] = valid
                continue
            source = np.linspace(0.0, 1.0, len(valid), dtype=np.float32)
            out[i, c] = np.interp(target, source, valid).astype(np.float32)
    return out


def _character_from_mat(path: Path) -> tuple[np.ndarray, np.ndarray]:
    import scipy.io as sio

    mat = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    names = [str(name) for name in np.asarray(mat["consts"].key).reshape(-1)]
    labels = np.asarray(mat["consts"].charlabels).reshape(-1).astype(np.int64) - 1
    series = [np.asarray(item, dtype=np.float64) for item in np.asarray(mat["mixout"]).reshape(-1)]
    length = DATASETS["CharacterTrajectories"]["length"]
    windows = np.empty((len(series), 3, length), dtype=np.float32)
    for row, item in enumerate(series):
        if item.shape[0] != 3:
            item = item.T
        for channel in range(3):
            windows[row, channel] = _resample_row(item[channel], length)
    out = DATA / "CharacterTrajectories.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, x=windows, y=labels.astype(np.int64))
    (DATA / "CharacterTrajectories_classes.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    return windows, labels.astype(np.int64)


def load_character() -> tuple[np.ndarray, np.ndarray]:
    path = DATA / "CharacterTrajectories.npz"
    if not path.is_file():
        path = TGCD / "data" / "CharacterTrajectories_T119.npz"
    if path.is_file():
        stored = np.load(path)
        return stored["x"].astype(np.float32), stored["y"].astype(np.int64)
    mat = DATA / "raw" / "mixoutALL_shifted.mat"
    if mat.is_file() and mat.stat().st_size > 1_000_000:
        return _character_from_mat(mat)
    raise FileNotFoundError(mat)


def _resample_row(series: np.ndarray, length: int) -> np.ndarray:
    values = np.asarray(series, dtype=np.float32).ravel()
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return np.zeros(length, dtype=np.float32)
    if len(values) == length:
        return values
    source = np.linspace(0.0, 1.0, len(values), dtype=np.float32)
    target = np.linspace(0.0, 1.0, length, dtype=np.float32)
    return np.interp(target, source, values).astype(np.float32)


def load_ucr(name: str) -> tuple[np.ndarray, np.ndarray]:
    path = DATA / f"{name}.npz"
    if path.is_file():
        stored = np.load(path)
        return stored["x"].astype(np.float32), stored["y"].astype(np.int64)
    from sktime.datasets import load_UCR_UEA_dataset

    nested, y = load_UCR_UEA_dataset(UCR_NAMES[name], return_type="nested_univ")
    y = np.asarray(y)
    classes = {label: i for i, label in enumerate(sorted(set(y.tolist()), key=lambda v: str(v)))}
    labels = np.asarray([classes[v] for v in y.tolist()], dtype=np.int64)
    spec = DATASETS[name]
    channels = int(nested.shape[1])
    windows = np.empty((len(nested), channels, spec["length"]), dtype=np.float32)
    for row in range(len(nested)):
        for channel in range(channels):
            windows[row, channel] = _resample_row(nested.iloc[row, channel], spec["length"])
    return windows, labels


def load_dsa() -> tuple[np.ndarray, np.ndarray]:
    import zipfile
    import urllib.request

    root = DATA / "DSA"
    marker = root / "ready.npy"
    if not marker.exists():
        root.mkdir(parents=True, exist_ok=True)
        archive = root / "daily_and_sports.zip"
        staged = DATA / "raw" / "dsa.zip"
        if not archive.exists() and staged.is_file() and staged.stat().st_size > 100_000_000:
            archive = staged
        if not archive.exists():
            url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00256/data.zip"
            print(f"download DSA {url}", flush=True)
            urllib.request.urlretrieve(url, archive)
        print("unpack DSA", flush=True)
        with zipfile.ZipFile(archive) as packed:
            packed.extractall(root)
        windows = []
        labels = []
        files = sorted(path for path in root.rglob("s*.txt") if path.is_file())
        if len(files) != 9120:
            raise RuntimeError(f"DSA 文件数是 {len(files)}，表格是 9120")
        for path in files:
            action = path.parents[1].name
            label = int(action.replace("a", "")) - 1
            table = np.loadtxt(path, delimiter=",", dtype=np.float32)
            if table.shape != (125, 45):
                raise RuntimeError(f"{path} 形状是 {table.shape}")
            windows.append(table.T)
            labels.append(label)
        x = np.stack(windows).astype(np.float32)
        y = np.asarray(labels, dtype=np.int64)
        np.save(root / "x.npy", x)
        np.save(root / "y.npy", y)
        np.save(marker, np.array([1]))
    return np.load(root / "x.npy"), np.load(root / "y.npy")


def load_vibration() -> tuple[np.ndarray, np.ndarray]:
    path = DATA / "Vibration.npz"
    if not path.is_file():
        path = ROOT.parent / "振动数据集" / "vibration_T1024.npz"
    stored = np.load(path)
    x = stored["x"].astype(np.float32)
    y = stored["y"].astype(np.int64)
    if x.shape[1:] != (1, 1024):
        raise RuntimeError(f"Vibration 形状是 {x.shape}")
    if len(np.unique(y)) != 20:
        raise RuntimeError(f"Vibration 类别数是 {len(np.unique(y))}")
    return x, y


def load_dataset(name: str) -> tuple[np.ndarray, np.ndarray]:
    if name == "CharacterTrajectories":
        return load_character()
    if name == "DSA":
        return load_dsa()
    if name == "Vibration":
        return load_vibration()
    if name in UCR_NAMES:
        return load_ucr(name)
    raise KeyError(name)


def packet(name: str, x: np.ndarray, y: np.ndarray, kind: str) -> tuple[np.ndarray, np.ndarray, dict]:
    spec = DATASETS[name]
    info = {"dataset": name, "packet": kind, "n_all": int(len(y)), "all_class_counts": class_counts(y)}
    if kind == "all":
        info.update({"n": int(len(y)), "k_true": int(len(np.unique(y))), "class_counts": class_counts(y)})
        return x, y, info
    if name == "CharacterTrajectories":
        import json

        stored = json.loads((TGCD / "runs" / "CharacterTrajectories" / "seed0" / "split.json").read_text(encoding="utf-8"))
        index = np.asarray(stored["train_unlabeled_idx"], dtype=np.int64)
        info.update(
            {
                "n": int(len(index)),
                "k_true": int(len(np.unique(y[index]))),
                "n_labeled": int(stored["n_labeled"]),
                "n_unlabeled": int(stored["n_unlabeled"]),
                "n_test": int(stored["n_test"]),
                "split": "stored seed0",
                "class_counts": class_counts(y[index]),
            }
        )
        return x[index], y[index], info
    sys.path.insert(0, str(TGCD / "code"))
    from tgcd.data.splits import make_split

    split = make_split(y, spec["n_unknown"], seed=0)
    index = split.train_unlabeled_idx
    counts = split.counts()
    info.update(
        {
            "n": int(len(index)),
            "k_true": int(len(np.unique(y[index]))),
            "n_labeled": counts["n_labeled"],
            "n_unlabeled": counts["n_unlabeled"],
            "n_test": counts["n_test"],
            "split": "make_split seed 0",
            "class_counts": class_counts(y[index]),
        }
    )
    return x[index], y[index], info
