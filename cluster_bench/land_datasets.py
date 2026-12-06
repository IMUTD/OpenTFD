"""Download the public sets and store them next to the project.

Each archive is written as data/{name}.npz with arrays x (N, C, T) and y.
The saved mix-split label vector is the reference for whether y matches the plan.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cluster_bench"))

from datautil import DATASETS, UCR_NAMES, load_dsa, load_ucr  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = ROOT / "data"
SPLIT = ROOT / "ts2vec终身" / "runs_mix20_baselines" / "split"
PUBLIC = ["Fungi", "GestureMidAirD1", "SwedishLeaf", "CharacterTrajectories", "DSA"]


def load_character() -> tuple[np.ndarray, np.ndarray]:
    from datautil import _character_from_mat

    return _character_from_mat(DATA / "raw" / "mixoutALL_shifted.mat")


def save(name: str, x: np.ndarray, y: np.ndarray) -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / f"{name}.npz"
    np.savez_compressed(path, x=np.asarray(x, dtype=np.float32), y=np.asarray(y, dtype=np.int64))
    print(f"wrote {path} x={x.shape} y={y.shape}", flush=True)


def main() -> None:
    for name in PUBLIC:
        print(f"load {name}", flush=True)
        if name == "DSA":
            x, y = load_dsa()
        elif name == "CharacterTrajectories":
            x, y = load_character()
        elif name in UCR_NAMES:
            x, y = load_ucr(name)
        else:
            raise KeyError(name)
        reference = np.load(SPLIT / f"{name}.npz")["y"]
        same = np.array_equal(np.asarray(y).reshape(-1), np.asarray(reference).reshape(-1))
        print(f"  y matches saved split: {same} loaded={len(y)} saved={len(reference)}", flush=True)
        if tuple(x.shape[1:]) != (DATASETS[name]["channels"], DATASETS[name]["length"]):
            raise RuntimeError(f"{name} shape {x.shape[1:]} != spec")
        save(name, x, y)


if __name__ == "__main__":
    main()
