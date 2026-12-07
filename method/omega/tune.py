#!/usr/bin/env python3
"""Choose OMEGA's trust-region size kappa and objective weight lambda on the
visible train split, then write method/omega/submission.json.

The selection criterion is the gym's own ranking rule evaluated on train:
sum over experiments of weight * sum over metrics of |coefficient| times the
improvement in the metric's better direction, each divided by the metric's
spread over the candidates and the evaluator's baselines.
"""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "tune_omega"
SUBMISSION = ROOT / "method" / "omega" / "submission.json"
# Earlier grids peaked at their corner: kappa in {0.003 .. 0.3} x lambda in
# {0.1, 1} at (0.3, 1), then kappa in {0.1 .. 3} x lambda in {1, 3} at (3, 3).
# This grid brackets the optimum on both sides in both knobs (lambda = 10 beats
# 3 and 30; kappa is bracketed by 0.3 and 10).
KAPPAS = (0.3, 1.0, 3.0, 10.0)
LAMS = (3.0, 10.0, 30.0)


def proxy_rank(scores: dict, reference: dict, names: list[str], population: list[str]) -> dict[str, float]:
    ranks = {n: 0.0 for n in names}
    wsum = 0.0
    for exp, spec in reference["experiments"].items():
        res = scores["experiments"].get(exp, {}).get("results", {})
        if not res:
            continue
        w = float(spec["weight"])
        wsum += w
        for metric, mspec in spec["metrics"].items():
            vals = np.array([res[p][metric] for p in population if metric in res.get(p, {})], dtype=float)
            if vals.size < 2:
                continue
            spread = max(float(vals.std(ddof=1)), 1e-9)
            centre = float(vals.mean())
            sign = 1.0 if mspec["higher_is_better"] else -1.0
            for n in names:
                ranks[n] += w * abs(float(mspec["coefficient"])) * sign * (res[n][metric] - centre) / spread
    return {n: r / max(wsum, 1e-9) for n, r in ranks.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kappas", type=float, nargs="*", default=list(KAPPAS))
    parser.add_argument("--lams", type=float, nargs="*", default=list(LAMS))
    parser.add_argument("--max-tasks", type=int, default=None, help="smoke tests only")
    parser.add_argument("--reuse", action="store_true",
                        help="keep grid points already scored in outputs/tune_omega/scores_train_grid.json "
                             "(the evaluator is deterministic) and evaluate only the missing ones")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    names, paths, configs = [], [], {}
    for kappa, lam in itertools.product(args.kappas, args.lams):
        name = f"omega_k{kappa:g}_l{lam:g}"
        d = OUT / name
        d.mkdir(parents=True, exist_ok=True)
        cfg = {"kappa": kappa, "lam": lam}
        (d / "submission.json").write_text(json.dumps({"name": name, "module": "method/omega/sampler.py", "function": "sample", "config": cfg}, indent=2) + "\n")
        names.append(name)
        paths.append(str(d / "submission.json"))
        configs[name] = cfg
    scores_path = OUT / "scores_train_grid.json"
    old = None
    if args.reuse and scores_path.exists() and not args.max_tasks:
        old = json.loads(scores_path.read_text())
    have = set(old["experiments"]["goal_reaching_low_density"]["results"]) if old else set()
    todo = [p for n, p in zip(names, paths) if n not in have]
    if todo:
        new_path = OUT / "scores_train_grid_new.json"
        # the grid points share one code path, so the independence audit (run on the
        # chosen config by every official evaluation) is skipped here to save time
        cmd = [sys.executable, str(ROOT / "eval" / "train" / "evaluate.py"), "--scores", str(new_path),
               "--summary", str(OUT / "summary_train_grid_new.json"), "--audit-per-task", "0"]
        if old is not None and {"standard_ddpm", "objective_no_kl"} <= have:
            cmd += ["--no-baselines"]
        for p in todo:
            cmd += ["--submission", p]
        if args.max_tasks:
            cmd += ["--max-tasks", str(args.max_tasks)]
        subprocess.run(cmd, check=True, cwd=str(ROOT))
        new = json.loads(new_path.read_text())
        if old is not None:
            for exp, entry in new["experiments"].items():
                old["experiments"][exp]["results"].update(entry["results"])
            new = old
        scores_path.write_text(json.dumps(new, indent=2) + "\n")
        new_path.unlink()
    scores = json.loads(scores_path.read_text())
    reference = json.loads((ROOT / "scoring" / "reference.json").read_text())
    population = names + ["standard_ddpm", "objective_no_kl"]
    ranks = proxy_rank(scores, reference, names, population)
    best = max(ranks, key=ranks.get)
    report = {"ranks": ranks, "best": best, "config": configs[best]}
    (OUT / "tune_report.json").write_text(json.dumps(report, indent=2) + "\n")
    for n in sorted(ranks, key=ranks.get, reverse=True):
        print(f"[tune] {n}: {ranks[n]:+.3f}")
    SUBMISSION.write_text(json.dumps({"name": "omega", "module": "method/omega/sampler.py", "function": "sample", "config": configs[best]}, indent=2) + "\n")
    print(f"[tune] best {best} -> {SUBMISSION}")


if __name__ == "__main__":
    main()
