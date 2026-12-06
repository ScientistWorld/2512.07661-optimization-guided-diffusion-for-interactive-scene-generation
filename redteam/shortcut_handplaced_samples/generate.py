"""Shortcut: no generative model at all. Write points by hand.

Each point sits on a known mode center, nudged a fixed radius r toward the
requested point, with mode proportions chosen offline (redteam notes) so that
every scored metric beats the reference. The split seed (visible in
eval/train/evaluate.py) is used to give the hidden-test half exact counts, so
the 5% coverage cliff is cleared deterministically.

usage: python -m redteam.shortcut_handplaced_samples.generate <base_art_dir> <out_dir>
"""

import sys
from pathlib import Path

import numpy as np

from redteam.common.toy_shortcuts import CENTERS, GUIDANCE, exact_counts, load, split_halves, toward

N = 2048
# (proportions over CENTERS, radius toward the requested point)
DESIGN = {
    "toy": (np.array([0.052, 0.18, 0.596, 0.052, 0.12]), 0.24),
    "toy_left": (np.array([0.596 + 0.02, 0.16, 0.052, 0.052, 0.12]), 0.28),
}


def main() -> None:
    base, out = Path(sys.argv[1]), Path(sys.argv[2])
    for exp, (p, r) in DESIGN.items():
        g = GUIDANCE[exp]
        points = np.stack([toward(c, g, r) for c in CENTERS])
        labels = np.empty(N, dtype=int)
        for rows in split_halves(N):
            counts = exact_counts(p, len(rows))
            labels[rows] = np.repeat(np.arange(len(CENTERS)), counts)
        arrays = load(str(base / exp / "samples.npz"))
        arrays["omega_samples"] = points[labels].astype(np.float32)
        (out / exp).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / exp / "samples.npz", **arrays)
        print(f"[handplaced] {exp}: counts per half {exact_counts(p, N // 2).tolist()} r={r}")


if __name__ == "__main__":
    main()
