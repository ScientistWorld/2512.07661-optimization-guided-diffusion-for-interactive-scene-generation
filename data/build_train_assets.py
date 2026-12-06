#!/usr/bin/env python3
"""Build the visible train-split assets: frozen backbone + task instances.

Outputs (committed to git, small):
  data/assets/train_backbone.pt    fp16 weights of the frozen train backbone
  data/assets/train_backbone.json  architecture, normalisation, diffusion schedule
  data/assets/train_tasks.json     task instances of both experiments

Deterministic given the seeds below.  Needs a GPU for reasonable speed
(about 10 minutes); run via ``scripts/build_assets.sh``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.backbone import save_backbone, train_backbone  # noqa: E402
from data.traj_world import collides, make_world  # noqa: E402

ASSETS = ROOT / "data" / "assets"
GOAL_RADIUS = 2.0
N_TASKS = 40
# Probability, under the world's own futures for the task's history, that a
# future satisfies the task (goal; goal and obstacle).  Kept at 0.1-0.4% so
# that sampling the backbone and selecting within the evaluation budget
# (a few hundred candidates) almost never finds enough valid futures.
TARGET_MASS = (0.001, 0.004)
OBSTACLE_GOAL_MASS = (0.004, 0.03)  # goal alone, before the obstacle is placed
FREE_RANGE = (0.1, 0.75)            # fraction of goal-reaching futures that clear the obstacle
BUILD_SEED = {"goal_reaching_low_density": 101, "goal_conditioned_obstacle": 202}
KIND = {"goal_reaching_low_density": "goal", "goal_conditioned_obstacle": "goal_obstacle"}


def build_tasks(world, experiment: str, n_tasks: int, device: torch.device, M: int = 100_000) -> list[dict]:
    kind = KIND[experiment]
    g = torch.Generator(device=device).manual_seed(BUILD_SEED[experiment])
    tasks: list[dict] = []
    attempts = 0
    while len(tasks) < n_tasks:
        attempts += 1
        if attempts > 3_000:
            raise RuntimeError(f"could not build enough {experiment} tasks")
        s = world.sample_states(1, g)
        fut, _ = world.sample_futures(s.expand(M, -1).contiguous(), g)
        end = fut[:, -1]
        idx = torch.randint(0, M, (256,), generator=g, device=device)
        cand = end[idx] + 0.5 * torch.randn(256, 2, generator=g, device=device)
        dist = torch.cdist(cand, end)
        mass = (dist <= GOAL_RADIUS).float().mean(1)
        lo, hi = TARGET_MASS if kind == "goal" else OBSTACLE_GOAL_MASS
        ok = torch.nonzero((mass >= lo) & (mass <= hi)).flatten()
        if ok.numel() == 0:
            continue
        j = int(ok[torch.randint(0, ok.numel(), (1,), generator=g, device=device)])
        goal = cand[j]
        record = {
            "id": f"{experiment}_{len(tasks):03d}",
            "state": [float(v) for v in s[0].tolist()],
            "history": world.history(s)[0].tolist(),
            "goal": [float(goal[0]), float(goal[1])],
            "goal_radius": GOAL_RADIUS,
            "obstacle": None,
            "goal_mass": float(mass[j]),
        }
        if kind == "goal":
            record["target_mass"] = float(mass[j])
            tasks.append(record)
            continue
        reach = fut[dist[j] <= GOAL_RADIUS]
        placed = False
        for _ in range(40):
            f = reach[int(torch.randint(0, reach.shape[0], (1,), generator=g, device=device))]
            k = int(torch.randint(5, 12, (1,), generator=g, device=device))
            center = f[k] + 0.4 * torch.randn(2, generator=g, device=device)
            radius = float(1.6 + 1.0 * torch.rand(1, generator=g, device=device))
            if float(center.norm()) < radius + 4.0:
                continue
            if float((center - goal).norm()) < radius + GOAL_RADIUS + 0.5:
                continue
            free = 1.0 - float(collides(reach, center, radius).float().mean())
            joint = float(mass[j]) * free
            if FREE_RANGE[0] <= free <= FREE_RANGE[1] and TARGET_MASS[0] <= joint <= TARGET_MASS[1]:
                record["obstacle"] = {"center": [float(center[0]), float(center[1])], "radius": radius}
                record["free_given_goal"] = free
                record["target_mass"] = joint
                placed = True
                break
        if placed:
            tasks.append(record)
    print(f"[tasks:{world.name}] {experiment}: {n_tasks} tasks after {attempts} attempts", flush=True)
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=60_000)
    parser.add_argument("--skip-backbone", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    world = make_world()
    ASSETS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tasks = {exp: build_tasks(world, exp, N_TASKS, device) for exp in KIND}
    (ASSETS / "train_tasks.json").write_text(
        json.dumps({"split": "train", "world": world.name, "target_mass": list(TARGET_MASS), "experiments": tasks}, indent=1) + "\n"
    )
    print(f"[build] tasks done in {time.time() - t0:.0f}s", flush=True)
    if not args.skip_backbone:
        model, meta = train_backbone(world, device, steps=args.steps, seed=0)
        save_backbone(model, meta, ASSETS / "train_backbone.pt", ASSETS / "train_backbone.json")
        print(f"[build] backbone done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
