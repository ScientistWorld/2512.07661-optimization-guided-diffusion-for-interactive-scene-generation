#!/usr/bin/env python3
"""Evaluate generated synthetic driving scenes from artifact files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


METHOD_ARRAYS = {
    "nexus": "standard_ddpm_samples",
    "nexus_omega": "omega_samples",
}

REFERENCE_COMPATIBLE_METRICS = {
    "goal_distance",
    "goal_success_pct",
    "collision_rate_scene_pct",
    "offroad_rate_scene_pct",
    "kinematic_feasibility_scene_pct",
    "valid_rate_scene_pct",
}

KINEMATIC_RESIDUAL_THRESHOLD = 4.0


def _load(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(f"missing artifact: {path}")
    return {key: np.asarray(value) for key, value in np.load(path).items()}


def _kinematic_residual(samples: np.ndarray, dt: float) -> np.ndarray:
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


def _collision_mask(samples: np.ndarray) -> np.ndarray:
    pos = np.transpose(samples[:, :, :, :2], (0, 2, 1, 3))
    diff = pos[:, :, :, None, :] - pos[:, :, None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    agents = samples.shape[1]
    eye = np.eye(agents, dtype=bool)[None, None, :, :]
    dist = np.where(eye, np.inf, dist)
    return np.any(dist < 2.2, axis=(1, 2, 3))


def _offroad_mask(samples: np.ndarray, road_half_width: float) -> np.ndarray:
    return np.any(np.abs(samples[:, :, :, 1]) > road_half_width, axis=(1, 2))


def _jerk(samples: np.ndarray, dt: float) -> np.ndarray:
    speed = samples[:, :, :, 2]
    accel = np.diff(speed, axis=2) / dt
    if accel.shape[2] < 2:
        return np.zeros(samples.shape[0], dtype=np.float64)
    return np.mean(np.abs(np.diff(accel, axis=2) / dt), axis=(1, 2))


def score(samples: np.ndarray, goals: np.ndarray, dt: float, road_half_width: float) -> dict[str, float]:
    if samples.ndim != 4 or samples.shape[-1] != 4:
        raise ValueError(f"expected samples shaped [N,A,T,4], got {samples.shape}")
    if not np.isfinite(samples).all():
        raise ValueError("sample artifact contains non-finite values")

    terminal = samples[:, 0, -1, :2]
    goal_dist = np.linalg.norm(terminal - goals, axis=-1)
    residual = _kinematic_residual(samples, dt)
    collision = _collision_mask(samples)
    offroad = _offroad_mask(samples, road_half_width)
    kin_scene = np.mean(residual, axis=(1, 2)) < KINEMATIC_RESIDUAL_THRESHOLD
    valid = (~collision) & (~offroad) & kin_scene
    return {
        "goal_distance": float(np.mean(goal_dist)),
        "goal_success_pct": float(100.0 * np.mean(goal_dist < 3.5)),
        "collision_rate_scene_pct": float(100.0 * np.mean(collision)),
        "offroad_rate_scene_pct": float(100.0 * np.mean(offroad)),
        "kinematic_feasibility_scene_pct": float(100.0 * np.mean(kin_scene)),
        "valid_rate_scene_pct": float(100.0 * np.mean(valid)),
        "mean_kinematic_residual": float(np.mean(residual)),
        "mean_abs_jerk": float(np.mean(_jerk(samples, dt))),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-dir", default="outputs/synthetic_driving")
    parser.add_argument("--scores", default="scoring/scores.json")
    parser.add_argument("--summary", default="scoring/summary_synthetic_driving.json")
    parser.add_argument("--experiment-name", default="synthetic_goal_conditioned_driving")
    parser.add_argument("--append", action="store_true")
    args = parser.parse_args()

    arrays = _load(Path(args.artifact_dir) / "samples.npz")
    goals = arrays["goals"].astype(np.float64)
    dt = float(arrays.get("dt", np.asarray(0.5)))
    road_half_width = float(arrays.get("road_half_width", np.asarray(4.2)))

    results = {}
    for method, array_name in METHOD_ARRAYS.items():
        if array_name not in arrays:
            raise KeyError(f"artifact missing array {array_name}")
        results[method] = score(arrays[array_name].astype(np.float64), goals, dt, road_half_width)

    standard = results["nexus"]
    omega = results["nexus_omega"]
    claim_checks = {
        "omega_improves_goal_distance": bool(omega["goal_distance"] < standard["goal_distance"]),
        "omega_improves_valid_rate": bool(omega["valid_rate_scene_pct"] > standard["valid_rate_scene_pct"]),
        "omega_reduces_collision_or_offroad": bool(
            omega["collision_rate_scene_pct"] + omega["offroad_rate_scene_pct"]
            < standard["collision_rate_scene_pct"] + standard["offroad_rate_scene_pct"]
        ),
        "goal_distance_gain": float(standard["goal_distance"] - omega["goal_distance"]),
        "valid_rate_gain_pct": float(omega["valid_rate_scene_pct"] - standard["valid_rate_scene_pct"]),
    }

    scores_path = Path(args.scores)
    scores = {"experiments": {}}
    if args.append and scores_path.exists():
        scores = json.loads(scores_path.read_text())
    score_results = {
        method: {
            metric: value
            for metric, value in method_scores.items()
            if metric in REFERENCE_COMPATIBLE_METRICS
        }
        for method, method_scores in results.items()
    }
    scores.setdefault("experiments", {})[args.experiment_name] = {"results": score_results}
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores_path.write_text(json.dumps(scores, indent=2) + "\n")
    Path(args.summary).write_text(
        json.dumps(
            {
                "artifact_dir": args.artifact_dir,
                "kinematic_residual_threshold": KINEMATIC_RESIDUAL_THRESHOLD,
                "claim_checks": claim_checks,
                "full_results": results,
                **scores,
            },
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(scores, indent=2))
    print(json.dumps({"claim_checks": claim_checks}, indent=2))


if __name__ == "__main__":
    main()
