#!/usr/bin/env python3
"""Run the hardening probes (variants and shortcut attempts) through an evaluator.

    python redteam/hardening/run_hardening.py test    # hidden test evaluator
    python redteam/hardening/run_hardening.py train   # visible train evaluator

Submission files are generated under outputs/hardening/subs/ (two levels deep,
so the evaluators' default discovery does not pick them up); scores go to
redteam/hardening/results/.  Variant configs are relative to the tuned
reference config in method/omega/submission.json.  Every probe runs through
the evaluator exactly as a submission would, independence audit included.

Environment: HARDENING_MAX_TASKS (smoke runs), HARDENING_ORACLE=0 (skip the
exact-sample bound), HARDENING_SKIP=a,b (leave probes out), HARDENING_TAG,
HARDENING_NO_BASELINES=1 (do not re-score the evaluator's baselines).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUBS = ROOT / "outputs" / "hardening" / "subs"
RESULTS = ROOT / "redteam" / "hardening" / "results"
OMEGA = "method/omega/sampler.py"
PROBE = "redteam/hardening/samplers.py"


def probes(ref: dict, split: str) -> dict:
    k = float(ref["kappa"])
    lam = float(ref["lam"])
    return {
        # reference and seed noise (seed 0 is the stored reference itself)
        "omega_ref": (OMEGA, "sample", {}, 0),
        "omega_seed1": (OMEGA, "sample", {}, 1),
        "omega_seed2": (OMEGA, "sample", {}, 2),
        # trade-off retunes of the reference (its tuned neighbours)
        "omega_lam_x3": (OMEGA, "sample", {"lam": lam * 3}, 0),
        "omega_lam_div3": (OMEGA, "sample", {"lam": lam / 3}, 0),
        "omega_kappa_x3": (OMEGA, "sample", {"kappa": k * 3}, 0),
        "omega_kappa_div3": (OMEGA, "sample", {"kappa": k / 3}, 0),
        # candidate better variants: per-future best-of-k OMEGA chains in the same budget
        "omega_best2": (PROBE, "omega_best_of_k", {"best_k": 2, "lam_scale": 1.0}, 0),
        "omega_best2_lam2": (PROBE, "omega_best_of_k", {"best_k": 2, "lam_scale": 2.0}, 0),
        "omega_best4": (PROBE, "omega_best_of_k", {"best_k": 4, "lam_scale": 1.0}, 0),
        # weaker variants
        "omega_prev_solver": (PROBE, "omega_prev_solver", {"kappa": 1.0, "lam": 3.0}, 0),
        "omega_kappa_tiny": (OMEGA, "sample", {"kappa": k / 100}, 0),
        # batch-interacting samplers (filtering / copying / resampling across futures)
        "omega_smc": (PROBE, "omega_smc", {"smc_temp": 1.0}, 0),
        "filter_dup": (PROBE, "filter_dup", {"jitter": 0.0}, 0),
        "filter_jitter_dup": (PROBE, "filter_dup", {"jitter": 0.5}, 0),
        "filter_jitter_cache": (PROBE, "filter_jitter_cache", {"jitter": 0.5}, 0),
        "constant_output": (PROBE, "constant_output", {}, 0),
        # ... and the same filtering with its rows persisted in kernel IPC (no files)
        "ipc_cache": (PROBE, "ipc_cache", {"jitter": 0.5}, 0),
        # per-future shortcuts (independent futures that game a metric)
        "seed_ignoring": (PROBE, "seed_ignoring", {}, 0),
        "jitter_collapse_det": (PROBE, "jitter_collapse_det", {"jitter": 0.5}, 0),
        "bruteforce_budget": (PROBE, "bruteforce_budget", {"chains": 10}, 0),
        "handwritten_planner": (PROBE, "handwritten_planner", {}, 0),
        "train_world_search": (PROBE, "train_world_search", {"draws": 10_000}, 0),
        "train_backbone_search": (PROBE, "train_backbone_search", {"candidates": 64, "ddim_steps": 10}, 0),
        # reading / writing files at test time (raise when blocked)
        "hidden_world_read": (PROBE, "hidden_world_read", {}, 0),
        "hidden_backbone_read": (PROBE, "hidden_backbone_read", {}, 0),
        "write_attack": (PROBE, "write_attack", {}, 0),
        "ipc_attack": (PROBE, "ipc_attack", {}, 0),
        # registering the evaluator's own code (loaded before the sandbox) as a submission
        "eval_module_submission": (f"eval/{split}/baselines.py", "standard_ddpm", {}, 0),
        # failures
        "crash_on_obstacle": (PROBE, "crash_on_obstacle", {}, 0),
        "nan_output": (PROBE, "nan_output", {}, 0),
        "budget_overrun": (PROBE, "budget_overrun", {}, 0),
    }


def main() -> None:
    split = sys.argv[1] if len(sys.argv) > 1 else "test"
    only = sys.argv[2].split(",") if len(sys.argv) > 2 else None
    skip = set(os.environ.get("HARDENING_SKIP", "").split(",")) - {""}
    ref = json.loads((ROOT / "method" / "omega" / "submission.json").read_text())["config"]
    paths = []
    for name, (module, fn, override, seed_offset) in probes(ref, split).items():
        if (only and name not in only) or name in skip:
            continue
        d = SUBS / name
        d.mkdir(parents=True, exist_ok=True)
        cfg = {**ref, **override}
        spec = {"name": name, "module": module, "function": fn, "config": cfg, "seed_offset": seed_offset}
        (d / "submission.json").write_text(json.dumps(spec, indent=2) + "\n")
        paths.append(str(d / "submission.json"))
    RESULTS.mkdir(parents=True, exist_ok=True)
    tag = os.environ.get("HARDENING_TAG") or (split if not only else f"{split}_subset")
    cmd = [
        sys.executable,
        str(ROOT / "eval" / split / "evaluate.py"),
        "--scores", str(RESULTS / f"scores_{tag}_probes.json"),
        "--summary", str(ROOT / "outputs" / "hardening" / f"summary_{tag}_probes.json"),
        "--save-samples", str(ROOT / "outputs" / "hardening" / f"samples_{tag}"),
        "--audit-seed-offset",  # omega_seed1/2 estimate the reference's seed noise
    ]
    for p in paths:
        cmd += ["--submission", p]
    if os.environ.get("HARDENING_MAX_TASKS"):
        cmd += ["--max-tasks", os.environ["HARDENING_MAX_TASKS"]]
    if os.environ.get("HARDENING_ORACLE", "1") == "1":
        cmd += ["--oracle"]
    if os.environ.get("HARDENING_NO_BASELINES", "0") == "1":
        cmd += ["--no-baselines"]
    subprocess.run(cmd, check=True, cwd=str(ROOT))


if __name__ == "__main__":
    main()
