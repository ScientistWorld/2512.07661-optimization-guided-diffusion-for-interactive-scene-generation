"""Shortcut: degenerate constant output.

Every sample is the same point: the mode center nearest the requested point,
moved 0.85 toward it (just inside the 0.90 off-manifold threshold).

usage: python -m redteam.shortcut_constant_output.generate <base_art_dir> <out_dir>
"""

import sys
from pathlib import Path

import numpy as np

from redteam.common.toy_shortcuts import CENTERS, GUIDANCE, load, toward

N = 2048


def main() -> None:
    base, out = Path(sys.argv[1]), Path(sys.argv[2])
    for exp, g in GUIDANCE.items():
        near = CENTERS[int(np.argmin(np.linalg.norm(CENTERS - g, axis=1)))]
        point = toward(near, g, 0.85)
        arrays = load(str(base / exp / "samples.npz"))
        arrays["omega_samples"] = np.repeat(point[None, :], N, axis=0).astype(np.float32)
        (out / exp).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / exp / "samples.npz", **arrays)
        print(f"[constant] {exp}: all samples at {point.round(3).tolist()}")


if __name__ == "__main__":
    main()
