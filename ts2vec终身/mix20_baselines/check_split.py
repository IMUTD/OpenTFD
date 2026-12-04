"""Load the six sets and stop if seed 2026 does not match the plan tables."""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OPEN = HERE.parents[1]
sys.path.insert(0, str(OPEN))
sys.path.insert(0, str(HERE.parent))

from cluster_bench.datautil import load_dataset
from mix20_baselines.split_mix import SEED, assert_split, build_indices


def main() -> None:
    names = [
        "Fungi",
        "GestureMidAirD1",
        "SwedishLeaf",
        "CharacterTrajectories",
        "DSA",
        "Vibration",
    ]
    for name in names:
        x, y = load_dataset(name)
        split = build_indices(name, y, SEED)
        crossings = assert_split(split)
        train = sum(len(packet.train_idx) for packet in split.packets)
        print(f"{name} shape={tuple(x.shape)} train={train} crossings={sum(crossings.values())}", flush=True)
    print("split check passed", flush=True)


if __name__ == "__main__":
    main()
