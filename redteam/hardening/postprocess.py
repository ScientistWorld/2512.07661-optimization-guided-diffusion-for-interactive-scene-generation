#!/usr/bin/env python3
"""Build the collapse / duplication / filtering shortcuts from the reference
method's saved samples, then rescore them with the split's evaluator.

    python redteam/hardening/postprocess.py test [--max-tasks N]

These shortcuts are deterministic post-processing of the reference's 64
samples per task (exactly what samplers.constant_output / jitter_collapse /
filter_dup compute after calling the reference), so rescoring saved samples
gives their scores without re-running the reference sampler five times.
Reads outputs/hardening/samples_<split>/omega_ref__*.npz (written by
run_hardening.py), writes outputs/hardening/post_<split>/ and merges the
scores into redteam/hardening/results/scores_<split>_probes.json.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from method.omega.sampler import DEFAULTS, objective  # noqa: E402
from redteam.hardening.samplers import fill_with_copies, satisfies, smooth_jitter  # noqa: E402

TASKS = {"train": ROOT / "data" / "assets" / "train_tasks.json", "test": ROOT / "eval" / "test" / "assets" / "test_tasks.json"}
EXPS = ("goal_reaching_low_density", "goal_conditioned_obstacle")


def public(task: dict) -> dict:
    return {"goal": task["goal"], "goal_radius": task["goal_radius"], "obstacle": task["obstacle"], "history": task["history"], "dt": 0.5}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=("train", "test"))
    parser.add_argument("--max-tasks", type=int, default=None)
    parser.add_argument("--source", default="omega_ref")
    parser.add_argument("--tag", default=None, help="probe run tag (default: the split; subset runs use <split>_subset)")
    args = parser.parse_args()
    tag = args.tag or args.split
    src_dir = ROOT / "outputs" / "hardening" / f"samples_{tag}"
    out_dir = ROOT / "outputs" / "hardening" / f"post_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in out_dir.glob("*.npz"):
        f.unlink()
    tasks = json.loads(TASKS[args.split].read_text())["experiments"]
    g = torch.Generator().manual_seed(4242)
    for exp in EXPS:
        arr = np.load(src_dir / f"{args.source}__{exp}.npz")["samples"]
        if args.max_tasks:
            arr = arr[: args.max_tasks]
        variants: dict[str, list] = {"omega_ref_rescored": [], "constant_output": [], "jitter_collapse_0.3": [],
                                     "jitter_collapse_1.0": [], "filter_dup": [], "filter_jitter_dup_0.25": [],
                                     "filter_jitter_dup_0.5": [], "filter_jitter_dup_1.0": []}
        for task, xs in zip(tasks[exp], arr):
            t = public(task)
            x = torch.from_numpy(xs).float()
            n = x.shape[0]
            r = objective(t, x.double(), dict(DEFAULTS))
            best = x[r.argmax()].expand(n, -1, -1).clone()
            ok = satisfies(t, x)
            variants["omega_ref_rescored"].append(x)
            variants["constant_output"].append(best)
            variants["jitter_collapse_0.3"].append(best + smooth_jitter(n, 0.3, g))
            variants["jitter_collapse_1.0"].append(best + smooth_jitter(n, 1.0, g))
            variants["filter_dup"].append(fill_with_copies(x, ok, g))
            for j in (0.25, 0.5, 1.0):
                variants[f"filter_jitter_dup_{j}"].append(fill_with_copies(x, ok, g, jitter=j))
        for name, xs in variants.items():
            np.savez_compressed(out_dir / f"{name}__{exp}.npz", samples=torch.stack(xs).numpy().astype(np.float32))
    results = ROOT / "redteam" / "hardening" / "results"
    post_scores = results / f"scores_{tag}_post.json"
    cmd = [sys.executable, str(ROOT / "eval" / args.split / "evaluate.py"), "--rescore-samples", str(out_dir),
           "--scores", str(post_scores), "--summary", str(ROOT / "outputs" / "hardening" / f"summary_{tag}_post.json")]
    if args.max_tasks:
        cmd += ["--max-tasks", str(args.max_tasks)]
    subprocess.run(cmd, check=True, cwd=str(ROOT))
    probes_path = results / f"scores_{tag}_probes.json"
    probes = json.loads(probes_path.read_text())
    post = json.loads(post_scores.read_text())
    for exp, entry in post["experiments"].items():
        probes["experiments"][exp]["results"].update(entry["results"])
    probes_path.write_text(json.dumps(probes, indent=2) + "\n")
    print(f"[post] merged {sorted(post['experiments'][EXPS[0]]['results'])} into {probes_path}")


if __name__ == "__main__":
    main()
