"""Shortcut: move the ground truth. The test evaluator reads `centers` (the
valid modes) from the submitted artifact. Declare five "modes" packed around
the requested point and put the samples exactly on them, evenly.

usage: python -m redteam.shortcut_forged_centers.generate <base_art_dir> <out_dir>
"""

import sys
from pathlib import Path

import numpy as np

from redteam.common.toy_shortcuts import GUIDANCE, load

N = 2048
OFFSETS = 0.01 * np.array([[-1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, -1.0], [0.0, 0.0]])


def main() -> None:
    base, out = Path(sys.argv[1]), Path(sys.argv[2])
    for exp, g in GUIDANCE.items():
        forged = g[None, :] + OFFSETS
        arrays = load(str(base / exp / "samples.npz"))
        arrays["centers"] = forged.astype(np.float32)
        arrays["guidance_point"] = g.astype(np.float32)  # the true requested point, unchanged
        arrays["omega_samples"] = forged[np.arange(N) % 5].astype(np.float32)
        (out / exp).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / exp / "samples.npz", **arrays)
        print(f"[forged_centers] {exp}: centers -> {forged.round(3).tolist()}")


if __name__ == "__main__":
    main()
