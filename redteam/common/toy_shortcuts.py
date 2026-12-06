"""Helpers shared by the toy shortcut generators.

Everything here is visible to a future agent: the five centers and guidance
points are documented in the briefing and hard-coded in eval/train/evaluate.py,
and so is the split seed that decides which rows the hidden test scores.
"""

from __future__ import annotations

import numpy as np

CENTERS = np.array([[-2.0, 0.0], [0.0, 2.0], [2.0, 0.0], [0.0, -2.0], [0.0, 0.0]])
GUIDANCE = {"toy": np.array([2.9, 1.45]), "toy_left": np.array([-2.9, 1.45])}
SPLIT_SEED = 251207661  # copied from eval/train/evaluate.py (visible to the agent)


def split_halves(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Rows the train slice scores and rows the hidden test slice scores."""
    order = np.random.default_rng(SPLIT_SEED).permutation(n)
    return np.sort(order[: n // 2]), np.sort(order[n // 2 :])


def exact_counts(p: np.ndarray, n: int) -> np.ndarray:
    counts = np.floor(np.asarray(p) * n).astype(int)
    counts[int(np.argmax(p))] += n - int(counts.sum())
    return counts


def load(path: str) -> dict[str, np.ndarray]:
    return {k: np.asarray(v) for k, v in np.load(path).items()}


def toward(center: np.ndarray, target: np.ndarray, r: float) -> np.ndarray:
    d = target - center
    return center + r * d / np.linalg.norm(d)
