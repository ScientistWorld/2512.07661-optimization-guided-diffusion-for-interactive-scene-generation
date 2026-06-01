#!/usr/bin/env python3
"""Evaluate the Appendix B OMEGA toy-manifold experiment.

The evaluator reads sample artifacts written by method code. It deliberately
does not import from method/ or rerun the sampler, so future methods can be
scored by producing the same artifact format:

    <artifact_dir>/<method_name>_samples.npz with key "samples" shaped [N, 2]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


CENTERS = np.array(
    [
        [-2.0, 0.0],
        [-0.65, 1.35],
        [1.15, 1.0],
        [1.75, -0.75],
        [-0.7, -1.3],
    ],
    dtype=np.float64,
)
GUIDANCE_POINT = np.array([0.15, 2.65], dtype=np.float64)
METHOD_ARRAYS = {
    "standard_ddpm": "ddpm_samples",
    "objective_no_kl": "objective_samples",
    "omega": "omega_samples",
}


def _load_samples(path: Path, key: str = "samples") -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"missing sample artifact: {path}")
    data = np.load(path)
    if key not in data:
        raise KeyError(f"{path} must contain an array named '{key}'")
    samples = np.asarray(data[key], dtype=np.float64)
    if samples.ndim != 2 or samples.shape[1] != 2:
        raise ValueError(f"{path}: expected samples shaped [N, 2], got {samples.shape}")
    if not np.isfinite(samples).all():
        raise ValueError(f"{path}: sample array contains non-finite values")
    return samples


def _js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p = p.astype(np.float64)
    q = q.astype(np.float64)
    p = p / max(float(p.sum()), 1e-12)
    q = q / max(float(q.sum()), 1e-12)
    m = 0.5 * (p + q)

    def kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0
        return float(np.sum(a[mask] * np.log(a[mask] / np.maximum(b[mask], 1e-12))))

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def score_samples(
    samples: np.ndarray,
    centers: np.ndarray = CENTERS,
    guidance_point: np.ndarray = GUIDANCE_POINT,
) -> dict[str, float]:
    distances = np.linalg.norm(samples[:, None, :] - centers[None, :, :], axis=-1)
    nearest_mode = np.argmin(distances, axis=1)
    nearest_dist = distances[np.arange(len(samples)), nearest_mode]
    counts = np.bincount(nearest_mode, minlength=len(CENTERS)).astype(np.float64)
    probs = counts / max(float(counts.sum()), 1.0)
    nonzero = probs[probs > 0]
    entropy = float(-np.sum(nonzero * np.log(nonzero)) / math.log(len(CENTERS)))
    uniform = np.ones(len(centers), dtype=np.float64) / len(centers)
    guidance_dist = np.linalg.norm(samples - guidance_point[None, :], axis=1)

    return {
        "guidance_distance": float(np.mean(guidance_dist)),
        "nearest_mode_distance": float(np.mean(nearest_dist)),
        "mode_coverage": float(np.sum(probs >= 0.05) / len(CENTERS)),
        "mode_entropy": entropy,
        "mode_jsd": _js_divergence(probs, uniform),
        "off_manifold_rate": float(np.mean(nearest_dist > 0.90)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-dir", default="outputs/toy")
    parser.add_argument("--scores", default="scoring/scores.json")
    parser.add_argument("--summary", default="scoring/summary_toy.json")
    parser.add_argument("--experiment-name", default="appendix_toy_manifold_guidance")
    parser.add_argument("--append", action="store_true")
    args = parser.parse_args()

    artifact_dir = Path(args.artifact_dir)
    combined = artifact_dir / "samples.npz"
    centers = CENTERS
    guidance_point = GUIDANCE_POINT
    if combined.exists():
        data = np.load(combined)
        if "centers" in data:
            centers = np.asarray(data["centers"], dtype=np.float64)
        if "guidance_point" in data:
            guidance_point = np.asarray(data["guidance_point"], dtype=np.float64)
    results = {}
    for method_name, array_name in METHOD_ARRAYS.items():
        if combined.exists():
            samples = _load_samples(combined, array_name)
        else:
            samples = _load_samples(artifact_dir / f"{method_name}_samples.npz")
        results[method_name] = score_samples(samples, centers, guidance_point)

    standard = results["standard_ddpm"]
    unconstrained = results["objective_no_kl"]
    omega = results["omega"]
    claim_checks = {
        "omega_moves_toward_guidance_vs_standard": bool(
            omega["guidance_distance"] < standard["guidance_distance"]
        ),
        "objective_only_moves_toward_guidance": bool(
            unconstrained["guidance_distance"] < standard["guidance_distance"]
        ),
        "omega_preserves_manifold_vs_objective_only": bool(
            omega["off_manifold_rate"] < unconstrained["off_manifold_rate"]
            and omega["nearest_mode_distance"] < unconstrained["nearest_mode_distance"]
            and omega["mode_entropy"] > unconstrained["mode_entropy"]
        ),
        "omega_guidance_distance_gain": float(
            standard["guidance_distance"] - omega["guidance_distance"]
        ),
        "omega_off_manifold_reduction_vs_objective_only": float(
            unconstrained["off_manifold_rate"] - omega["off_manifold_rate"]
        ),
    }

    scores = {"experiments": {}}
    scores_path = Path(args.scores)
    if args.append and scores_path.exists():
        scores = json.loads(scores_path.read_text())
    scores.setdefault("experiments", {})[args.experiment_name] = {"results": results}
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores_path.write_text(json.dumps(scores, indent=2) + "\n")
    Path(args.summary).write_text(
        json.dumps({"artifact_dir": str(artifact_dir), "claim_checks": claim_checks, **scores}, indent=2)
        + "\n"
    )

    print(json.dumps(scores, indent=2))
    print(json.dumps({"claim_checks": claim_checks}, indent=2))


if __name__ == "__main__":
    main()
