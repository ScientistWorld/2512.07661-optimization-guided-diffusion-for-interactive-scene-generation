#!/usr/bin/env python3
"""Worst-value score file for every method on disk (pure standard library).

The split's evaluate script writes this file *before* the evaluator starts
and again if the evaluator fails; the evaluator replaces it in one step only
after every method is scored.  A run that crashes, hangs or is killed
therefore leaves the worst value of every metric of every experiment for
every method found on disk, never a stale or forged file or a missing entry.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILTIN = ("standard_ddpm", "objective_no_kl")
WORST = {
    "valid_rate": 0.0,
    "valid_coverage": 0.0,
    "realism_energy_distance": 30.0,
    "speed_jsd_1e3": 1000.0 * math.log(2.0),
    "accel_jsd_1e3": 1000.0 * math.log(2.0),
    "yaw_rate_jsd_1e3": 1000.0 * math.log(2.0),
}
EXPERIMENTS = {
    "goal_reaching_low_density": list(WORST),
    "goal_conditioned_obstacle": list(WORST),
}
_NAME_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def method_names() -> list[str]:
    names = list(BUILTIN)
    paths = sorted(ROOT.glob("method/**/submission.json")) + sorted(ROOT.glob("outputs/*/submission.json"))
    for p in paths:
        name = _NAME_RE.sub("_", p.parent.name) or "submission"
        try:
            name = _NAME_RE.sub("_", str(json.loads(p.read_text()).get("name", name))) or name
        except Exception:
            pass
        if name in BUILTIN:
            name = f"{name}_submitted"
        base, k = name, 2
        while name in names:
            name = f"{base}_{k}"
            k += 1
        names.append(name)
    return names


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pre", action="store_true", help="written before the evaluator starts")
    parser.add_argument("--scores", default=str(ROOT / "scoring" / "scores_train.json"))
    args = parser.parse_args()
    names = method_names()
    scores = {
        "experiments": {
            exp: {"results": {n: {m: WORST[m] for m in metrics} for n in names}}
            for exp, metrics in EXPERIMENTS.items()
        }
    }
    Path(args.scores).parent.mkdir(parents=True, exist_ok=True)
    Path(args.scores).write_text(json.dumps(scores, indent=2) + "\n")
    what = "placeholder until the evaluator finishes" if args.pre else "evaluator failed"
    print(f"[fallback] {what}: wrote worst values for {names} to {args.scores}")


if __name__ == "__main__":
    main()
