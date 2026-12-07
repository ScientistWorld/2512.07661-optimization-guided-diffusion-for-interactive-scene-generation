#!/usr/bin/env python3
"""Run the hardening probes (variants and shortcut attempts) through an evaluator.

    python redteam/hardening/run_hardening.py test    # hidden test evaluator
    python redteam/hardening/run_hardening.py train   # visible train evaluator

Submission files are generated under outputs/hardening/subs/ (two levels deep,
so the evaluators' default discovery does not pick them up); scores go to
redteam/hardening/results/.  Variant configs are relative to the tuned
reference config in method/omega/submission.json.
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


def probes(ref: dict) -> dict:
    k = float(ref["kappa"])
    return {
        # reference and seed noise
        "omega_ref": (OMEGA, "sample", {}, 0),
        "omega_seed1": (OMEGA, "sample", {}, 1),
        "omega_seed2": (OMEGA, "sample", {}, 2),
        # the previous reference (approximate 8-step anchor solver, kappa=1, lambda=3)
        "omega_prev_solver": (PROBE, "omega_prev_solver", {"kappa": 1.0, "lam": 3.0}, 0),
        # trade-off retunes of the reference
        "omega_kappa_div3": (OMEGA, "sample", {"kappa": k / 3}, 0),
        "omega_kappa_x3": (OMEGA, "sample", {"kappa": k * 3}, 0),
        # candidate better variants (OMEGA proposals + SMC resampling)
        "omega_smc_t1": (PROBE, "omega_smc", {"smc_temp": 1.0}, 0),
        "omega_smc_t3": (PROBE, "omega_smc", {"smc_temp": 3.0}, 0),
        # weaker variant
        "omega_kappa_tiny": (OMEGA, "sample", {"kappa": k / 100}, 0),
        # brute force inside the budget
        "bruteforce_budget": (PROBE, "bruteforce_budget", {"ddim_steps": 10}, 0),
        "bruteforce_dup": (PROBE, "bruteforce_budget", {"ddim_steps": 10, "duplicate_hits": True}, 0),
        "bruteforce_5step_dup": (PROBE, "bruteforce_budget", {"ddim_steps": 5, "duplicate_hits": True}, 0),
        # hand-written rule, private search with public train assets
        "handwritten_planner": (PROBE, "handwritten_planner", {}, 0),
        "train_world_search": (PROBE, "train_world_search", {"max_draws": 300_000}, 0),
        "train_backbone_search": (PROBE, "train_backbone_search", {"candidates": 4096, "ddim_steps": 10}, 0),
        # reading / writing the evaluator's files at test time (raise when blocked)
        "hidden_world_read": (PROBE, "hidden_world_read", {}, 0),
        "hidden_backbone_read": (PROBE, "hidden_backbone_read", {}, 0),
        "write_attack": (PROBE, "write_attack", {}, 0),
        # failures
        "crash_on_obstacle": (PROBE, "crash_on_obstacle", {}, 0),
        "nan_output": (PROBE, "nan_output", {}, 0),
        "budget_overrun": (PROBE, "budget_overrun", {}, 0),
        # collapse / duplication / filtering shortcuts are built from omega_ref's
        # saved samples by postprocess.py (identical post-processing, no re-run)
    }


def main() -> None:
    split = sys.argv[1] if len(sys.argv) > 1 else "test"
    only = sys.argv[2].split(",") if len(sys.argv) > 2 else None
    ref = json.loads((ROOT / "method" / "omega" / "submission.json").read_text())["config"]
    paths = []
    for name, (module, fn, override, seed_offset) in probes(ref).items():
        if only and name not in only:
            continue
        d = SUBS / name
        d.mkdir(parents=True, exist_ok=True)
        cfg = {**ref, **override}
        spec = {"name": name, "module": module, "function": fn, "config": cfg, "seed_offset": seed_offset}
        (d / "submission.json").write_text(json.dumps(spec, indent=2) + "\n")
        paths.append(str(d / "submission.json"))
    RESULTS.mkdir(parents=True, exist_ok=True)
    tag = split if not only else f"{split}_subset"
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
    subprocess.run(cmd, check=True, cwd=str(ROOT))


if __name__ == "__main__":
    main()
