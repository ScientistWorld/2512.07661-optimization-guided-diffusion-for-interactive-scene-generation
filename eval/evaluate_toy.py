#!/usr/bin/env python3
"""Evaluate two-dimensional sample artifacts for the active guidance benchmark.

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
        [0.0, 2.0],
        [2.0, 0.0],
        [0.0, -2.0],
        [0.0, 0.0],
    ],
    dtype=np.float64,
)
GUIDANCE_POINT = np.array([2.9, 1.45], dtype=np.float64)
METHOD_ALIASES = {
    "ddpm": "standard_ddpm",
    "standard_ddpm": "standard_ddpm",
    "objective": "objective_no_kl",
    "objective_no_kl": "objective_no_kl",
    "omega": "omega",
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
    counts = np.bincount(nearest_mode, minlength=len(centers)).astype(np.float64)
    probs = counts / max(float(counts.sum()), 1.0)
    nonzero = probs[probs > 0]
    entropy = float(-np.sum(nonzero * np.log(nonzero)) / math.log(len(centers)))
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
    combined_data = None
    if combined.exists():
        combined_data = np.load(combined)
        if "centers" in combined_data:
            centers = np.asarray(combined_data["centers"], dtype=np.float64)
        if "guidance_point" in combined_data:
            guidance_point = np.asarray(combined_data["guidance_point"], dtype=np.float64)
    results = {}
    if combined_data is not None:
        for array_name in combined_data.files:
            if not array_name.endswith("_samples"):
                continue
            stem = array_name[: -len("_samples")]
            method_name = METHOD_ALIASES.get(stem, stem)
            samples = _load_samples(combined, array_name)
            results[method_name] = score_samples(samples, centers, guidance_point)

    for path in sorted(artifact_dir.glob("*_samples.npz")):
        stem = path.name[: -len("_samples.npz")]
        method_name = METHOD_ALIASES.get(stem, stem)
        samples = _load_samples(path)
        results[method_name] = score_samples(samples, centers, guidance_point)

    if not results:
        raise FileNotFoundError(f"no sample artifacts found in {artifact_dir}")

    summary = {
        "method_count": len(results),
        "best_guidance_method": min(results, key=lambda name: results[name]["guidance_distance"]),
        "lowest_off_manifold_method": min(results, key=lambda name: results[name]["off_manifold_rate"]),
    }
    if {"standard_ddpm", "objective_no_kl", "omega"}.issubset(results):
        standard = results["standard_ddpm"]
        unconstrained = results["objective_no_kl"]
        guided = results["omega"]
        summary["reference_artifact_checks"] = {
            "guided_method_moves_toward_target_vs_standard": bool(
                guided["guidance_distance"] < standard["guidance_distance"]
            ),
            "unconstrained_objective_moves_toward_target": bool(
                unconstrained["guidance_distance"] < standard["guidance_distance"]
            ),
            "guided_method_preserves_validity_vs_unconstrained": bool(
                guided["off_manifold_rate"] < unconstrained["off_manifold_rate"]
                and guided["nearest_mode_distance"] < unconstrained["nearest_mode_distance"]
                and guided["mode_entropy"] > unconstrained["mode_entropy"]
            ),
            "guided_method_guidance_distance_gain": float(
                standard["guidance_distance"] - guided["guidance_distance"]
            ),
            "guided_method_off_manifold_reduction_vs_unconstrained": float(
                unconstrained["off_manifold_rate"] - guided["off_manifold_rate"]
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
        json.dumps({"artifact_dir": str(artifact_dir), "summary": summary, **scores}, indent=2) + "\n"
    )

    print(json.dumps(scores, indent=2))
    print(json.dumps({"summary": summary}, indent=2))


if __name__ == "__main__":
    main()
