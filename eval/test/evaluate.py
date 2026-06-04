#!/usr/bin/env python3
"""Held-out test-slice evaluator for generated benchmark artifacts.

The test slice scores the same artifact interface as eval/train/ but uses the
complementary half of each generated sample set and writes test-marked outputs.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


SLICE = "test"
SPLIT_SEED = 251207661
TOY_CENTERS = np.array(
    [
        [-2.0, 0.0],
        [0.0, 2.0],
        [2.0, 0.0],
        [0.0, -2.0],
        [0.0, 0.0],
    ],
    dtype=np.float64,
)
TOY_GUIDANCE_POINT = np.array([2.9, 1.45], dtype=np.float64)
TOY_ALIASES = {
    "ddpm": "standard_ddpm",
    "standard_ddpm": "standard_ddpm",
    "objective": "objective_no_kl",
    "objective_no_kl": "objective_no_kl",
    "omega": "omega",
}
SYNTHETIC_ALIASES = {
    "standard_ddpm": "nexus",
    "nexus": "nexus",
    "omega": "nexus_omega",
    "nexus_omega": "nexus_omega",
}
SYNTHETIC_REFERENCE_METRICS = {
    "goal_distance",
    "goal_success_pct",
    "n_dist_jsd_1e3",
    "l_dev_jsd_1e3",
    "a_dev_jsd_1e3",
    "speed_jsd_1e3",
    "collision_rate_scene_pct",
    "collision_rate_agent_pct",
    "offroad_rate_scene_pct",
    "offroad_rate_agent_pct",
    "kinematic_feasibility_scene_pct",
    "kinematic_feasibility_agent_pct",
    "valid_rate_scene_pct",
    "mean_kinematic_residual",
    "strict_kinematic_feasibility_scene_pct",
    "strict_kinematic_feasibility_agent_pct",
    "strict_valid_rate_scene_pct",
}
KINEMATIC_RESIDUAL_THRESHOLD = 4.0
STRICT_KINEMATIC_RESIDUAL_THRESHOLD = 1.5


def split_rows(array: np.ndarray, seed: int = SPLIT_SEED) -> np.ndarray:
    """Return the held-out half of an artifact along axis 0."""
    count = int(array.shape[0])
    if count < 2:
        raise ValueError(f"need at least two rows to split, got {count}")
    order = np.random.default_rng(seed).permutation(count)
    selected = np.sort(order[count // 2 :])
    return array[selected]


def load_npz(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(f"missing artifact: {path}")
    return {key: np.asarray(value) for key, value in np.load(path).items()}


def expected_methods(path: Path, experiment_name: str) -> set[str] | None:
    if not path.exists():
        return None
    scores = json.loads(path.read_text())
    experiments = scores.get("experiments", {})
    if experiment_name in experiments:
        return set(experiments[experiment_name].get("results", {}).keys())
    methods: set[str] = set()
    for experiment in experiments.values():
        methods.update(experiment.get("results", {}).keys())
    return methods or None


def filter_methods(
    results: dict[str, dict[str, float]],
    required_methods: set[str] | None,
) -> dict[str, dict[str, float]]:
    if required_methods is None:
        return results
    missing = sorted(required_methods - set(results))
    if missing:
        raise KeyError(f"test artifacts are missing methods scored by train slice: {missing}")
    return {method: results[method] for method in sorted(required_methods)}


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p = p.astype(np.float64)
    q = q.astype(np.float64)
    p = p / max(float(p.sum()), 1e-12)
    q = q / max(float(q.sum()), 1e-12)
    midpoint = 0.5 * (p + q)

    def kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0
        return float(np.sum(a[mask] * np.log(a[mask] / np.maximum(b[mask], 1e-12))))

    return 0.5 * kl(p, midpoint) + 0.5 * kl(q, midpoint)


def score_toy_samples(
    samples: np.ndarray,
    centers: np.ndarray,
    guidance_point: np.ndarray,
) -> dict[str, float]:
    if samples.ndim != 2 or samples.shape[1] != 2:
        raise ValueError(f"expected toy samples shaped [N, 2], got {samples.shape}")
    if not np.isfinite(samples).all():
        raise ValueError("toy samples contain non-finite values")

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
        "mode_coverage": float(np.sum(probs >= 0.05) / len(centers)),
        "mode_entropy": entropy,
        "mode_jsd": js_divergence(probs, uniform),
        "off_manifold_rate": float(np.mean(nearest_dist > 0.90)),
    }


def discover_toy_artifacts(artifact_dir: Path) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    combined = artifact_dir / "samples.npz"
    centers = TOY_CENTERS
    guidance_point = TOY_GUIDANCE_POINT
    artifacts: dict[str, np.ndarray] = {}

    if combined.exists():
        arrays = load_npz(combined)
        if "centers" in arrays:
            centers = np.asarray(arrays["centers"], dtype=np.float64)
        if "guidance_point" in arrays:
            guidance_point = np.asarray(arrays["guidance_point"], dtype=np.float64)
        for key, value in arrays.items():
            if key.endswith("_samples") and isinstance(value, np.ndarray):
                stem = key[: -len("_samples")]
                method = TOY_ALIASES.get(stem, stem)
                artifacts[method] = np.asarray(value, dtype=np.float64)

    for path in sorted(artifact_dir.glob("*_samples.npz")):
        method = path.name[: -len("_samples.npz")]
        artifacts[method] = load_npz(path)["samples"].astype(np.float64)

    if not artifacts:
        raise FileNotFoundError(f"no toy sample artifacts found in {artifact_dir}")
    return artifacts, centers, guidance_point


def evaluate_toy(artifact_dir: Path) -> tuple[dict[str, dict[str, float]], dict[str, object]]:
    artifacts, centers, guidance_point = discover_toy_artifacts(artifact_dir)
    results = {
        method: score_toy_samples(split_rows(samples), centers, guidance_point)
        for method, samples in sorted(artifacts.items())
    }
    return results, {
        "artifact_dir": str(artifact_dir),
        "slice": SLICE,
        "split_seed": SPLIT_SEED,
        "split_rule": "seeded 50/50 sample split; test uses the second half of the permutation",
    }


def kinematic_residual(samples: np.ndarray, dt: float) -> np.ndarray:
    pos = samples[:, :, :, :2]
    speed = np.clip(samples[:, :, :, 2], 0.0, 20.0)
    heading = samples[:, :, :, 3]
    pred = np.stack(
        [
            speed[:, :, :-1] * np.cos(heading[:, :, :-1]),
            speed[:, :, :-1] * np.sin(heading[:, :, :-1]),
        ],
        axis=-1,
    ) * dt
    residual = pos[:, :, 1:] - pos[:, :, :-1] - pred
    return np.linalg.norm(residual, axis=-1)


def collision_mask(samples: np.ndarray) -> np.ndarray:
    pos = np.transpose(samples[:, :, :, :2], (0, 2, 1, 3))
    diff = pos[:, :, :, None, :] - pos[:, :, None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    agents = samples.shape[1]
    eye = np.eye(agents, dtype=bool)[None, None, :, :]
    dist = np.where(eye, np.inf, dist)
    return np.any(dist < 2.2, axis=(1, 2, 3))


def collision_agent_mask(samples: np.ndarray) -> np.ndarray:
    pos = np.transpose(samples[:, :, :, :2], (0, 2, 1, 3))
    diff = pos[:, :, :, None, :] - pos[:, :, None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    agents = samples.shape[1]
    eye = np.eye(agents, dtype=bool)[None, None, :, :]
    dist = np.where(eye, np.inf, dist)
    return np.any(dist < 2.2, axis=(1, 2))


def offroad_mask(samples: np.ndarray, road_half_width: float) -> np.ndarray:
    return np.any(np.abs(samples[:, :, :, 1]) > road_half_width, axis=(1, 2))


def offroad_agent_mask(samples: np.ndarray, road_half_width: float) -> np.ndarray:
    return np.any(np.abs(samples[:, :, :, 1]) > road_half_width, axis=2)


def histogram_jsd_1e3(values: np.ndarray, reference: np.ndarray, bins: int, value_range: tuple[float, float]) -> float:
    hist, _ = np.histogram(values.reshape(-1), bins=bins, range=value_range)
    ref_hist, _ = np.histogram(reference.reshape(-1), bins=bins, range=value_range)
    return 1000.0 * js_divergence(hist.astype(np.float64), ref_hist.astype(np.float64))


def nearest_agent_distances(samples: np.ndarray) -> np.ndarray:
    pos = np.transpose(samples[:, :, :, :2], (0, 2, 1, 3))
    diff = pos[:, :, :, None, :] - pos[:, :, None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    agents = samples.shape[1]
    eye = np.eye(agents, dtype=bool)[None, None, :, :]
    return np.min(np.where(eye, np.inf, dist), axis=-1)


def lateral_deviation(samples: np.ndarray) -> np.ndarray:
    lane_centers = np.array([-1.8, 1.8], dtype=np.float64)
    return np.min(np.abs(samples[:, :, :, 1, None] - lane_centers[None, None, None, :]), axis=-1)


def acceleration(samples: np.ndarray, dt: float) -> np.ndarray:
    return np.diff(samples[:, :, :, 2], axis=2) / dt


def distributional_metrics(samples: np.ndarray, reference: np.ndarray, dt: float) -> dict[str, float]:
    return {
        "n_dist_jsd_1e3": histogram_jsd_1e3(
            nearest_agent_distances(samples), nearest_agent_distances(reference), 32, (0.0, 50.0)
        ),
        "l_dev_jsd_1e3": histogram_jsd_1e3(
            lateral_deviation(samples), lateral_deviation(reference), 32, (0.0, 4.5)
        ),
        "a_dev_jsd_1e3": histogram_jsd_1e3(
            acceleration(samples, dt), acceleration(reference, dt), 32, (-8.0, 8.0)
        ),
        "speed_jsd_1e3": histogram_jsd_1e3(samples[:, :, :, 2], reference[:, :, :, 2], 32, (0.0, 20.0)),
    }


def score_synthetic_samples(
    samples: np.ndarray,
    goals: np.ndarray,
    reference: np.ndarray,
    dt: float,
    road_half_width: float,
) -> dict[str, float]:
    if samples.ndim != 4 or samples.shape[-1] != 4:
        raise ValueError(f"expected synthetic samples shaped [N,A,T,4], got {samples.shape}")
    if samples.shape[0] != goals.shape[0]:
        raise ValueError("synthetic samples and goals have mismatched scene counts")
    if samples.shape != reference.shape:
        raise ValueError("synthetic samples and reference trajectories have mismatched shapes")
    if not np.isfinite(samples).all():
        raise ValueError("synthetic samples contain non-finite values")

    terminal = samples[:, 0, -1, :2]
    goal_dist = np.linalg.norm(terminal - goals, axis=-1)
    residual = kinematic_residual(samples, dt)
    collision = collision_mask(samples)
    collision_agent = collision_agent_mask(samples)
    offroad = offroad_mask(samples, road_half_width)
    offroad_agent = offroad_agent_mask(samples, road_half_width)
    kin_agent = np.mean(residual, axis=2) < KINEMATIC_RESIDUAL_THRESHOLD
    kin_scene = np.mean(residual, axis=(1, 2)) < KINEMATIC_RESIDUAL_THRESHOLD
    strict_kin_agent = np.mean(residual, axis=2) < STRICT_KINEMATIC_RESIDUAL_THRESHOLD
    strict_kin_scene = np.mean(residual, axis=(1, 2)) < STRICT_KINEMATIC_RESIDUAL_THRESHOLD
    valid = (~collision) & (~offroad) & kin_scene
    strict_valid = (~collision) & (~offroad) & strict_kin_scene
    full = {
        "goal_distance": float(np.mean(goal_dist)),
        "goal_success_pct": float(100.0 * np.mean(goal_dist < 3.5)),
        "collision_rate_agent_pct": float(100.0 * np.mean(collision_agent)),
        "collision_rate_scene_pct": float(100.0 * np.mean(collision)),
        "offroad_rate_agent_pct": float(100.0 * np.mean(offroad_agent)),
        "offroad_rate_scene_pct": float(100.0 * np.mean(offroad)),
        "kinematic_feasibility_agent_pct": float(100.0 * np.mean(kin_agent)),
        "kinematic_feasibility_scene_pct": float(100.0 * np.mean(kin_scene)),
        "valid_rate_scene_pct": float(100.0 * np.mean(valid)),
        "mean_kinematic_residual": float(np.mean(residual)),
        "strict_kinematic_feasibility_agent_pct": float(100.0 * np.mean(strict_kin_agent)),
        "strict_kinematic_feasibility_scene_pct": float(100.0 * np.mean(strict_kin_scene)),
        "strict_valid_rate_scene_pct": float(100.0 * np.mean(strict_valid)),
    }
    full.update(distributional_metrics(samples, reference, dt))
    return {
        metric: value
        for metric, value in full.items()
        if metric in SYNTHETIC_REFERENCE_METRICS
    }


def evaluate_synthetic(artifact_dir: Path) -> tuple[dict[str, dict[str, float]], dict[str, object]]:
    arrays = load_npz(artifact_dir / "samples.npz")
    goals = split_rows(arrays["goals"].astype(np.float64))
    reference = split_rows(arrays["init_reference"].astype(np.float64))
    dt = float(arrays.get("dt", np.asarray(0.5)))
    road_half_width = float(arrays.get("road_half_width", np.asarray(4.2)))

    results: dict[str, dict[str, float]] = {}
    for key, value in sorted(arrays.items()):
        if not key.endswith("_samples"):
            continue
        stem = key[: -len("_samples")]
        method = SYNTHETIC_ALIASES.get(stem, stem)
        results[method] = score_synthetic_samples(
            split_rows(np.asarray(value, dtype=np.float64)),
            goals,
            reference,
            dt,
            road_half_width,
        )
    if not results:
        raise FileNotFoundError(f"no synthetic sample arrays found in {artifact_dir / 'samples.npz'}")
    return results, {
        "artifact_dir": str(artifact_dir),
        "slice": SLICE,
        "split_seed": SPLIT_SEED,
        "split_rule": "seeded 50/50 scene split; test uses the second half of the permutation",
        "kinematic_residual_threshold": KINEMATIC_RESIDUAL_THRESHOLD,
        "strict_kinematic_residual_threshold": STRICT_KINEMATIC_RESIDUAL_THRESHOLD,
    }


def write_scores(
    scores_path: Path,
    summary_path: Path,
    experiment_name: str,
    results: dict[str, dict[str, float]],
    summary: dict[str, object],
    append: bool,
) -> None:
    scores = {"experiments": {}}
    if append and scores_path.exists():
        scores = json.loads(scores_path.read_text())
    scores.setdefault("experiments", {})[experiment_name] = {"results": results}
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores_path.write_text(json.dumps(scores, indent=2) + "\n")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps({**summary, "experiments": {experiment_name: {"results": results}}}, indent=2)
        + "\n"
    )
    print(json.dumps(scores, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=["toy", "synthetic_driving"], default="toy")
    parser.add_argument("--artifact-dir", default="outputs/toy")
    parser.add_argument("--scores", default="scoring/scores_test.json")
    parser.add_argument("--summary", default="scoring/summary_test.json")
    parser.add_argument("--experiment-name", default="appendix_toy_manifold_guidance")
    parser.add_argument("--method-source-scores", default="scoring/scores_train.json")
    parser.add_argument("--append", action="store_true")
    args = parser.parse_args()

    artifact_dir = Path(args.artifact_dir)
    if args.kind == "synthetic_driving":
        results, summary = evaluate_synthetic(artifact_dir)
    else:
        results, summary = evaluate_toy(artifact_dir)
    required = expected_methods(Path(args.method_source_scores), args.experiment_name)
    filtered = filter_methods(results, required)
    summary["method_source_scores"] = args.method_source_scores
    write_scores(
        Path(args.scores),
        Path(args.summary),
        args.experiment_name,
        filtered,
        summary,
        args.append,
    )


if __name__ == "__main__":
    main()
