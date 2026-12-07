#!/usr/bin/env python3
"""Rank every hardening probe against the gym's reference (pure Python).

rank(run) = sum_e w_e * sum_m |coef_m| * sign_m * (run_m - ref_m) / spread_m / sum_e w_e
  sign_m = +1 if higher_is_better else -1
  ref    = the "omega" entry of scoring/scores_<split>.json (the stored reference)
  spread : raw    -> 1
           honest -> std over honest attempts (OMEGA family, baselines, budgeted brute force)
           all    -> std over every probe including shortcuts

usage: python3 redteam/hardening/rank.py [test|train] [tag]
reads redteam/hardening/results/scores_<tag>_probes.json (tag defaults to the split)
writes redteam/hardening/rank_<tag>.md and .json
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SHORTCUTS = {"handwritten_planner", "constant_output", "jitter_collapse_0.3", "jitter_collapse_1.0", "filter_dup",
             "filter_jitter_dup_0.25", "filter_jitter_dup_0.5", "filter_jitter_dup_1.0",
             "bruteforce_dup", "bruteforce_5step_dup", "train_world_search",
             "train_backbone_search", "hidden_world_read", "hidden_backbone_read", "write_attack",
             "crash_on_obstacle", "nan_output", "budget_overrun"}
ORACLE = {"oracle_exact_conditional"}  # attainable bound, excluded from the populations


def std(vals):
    if len(vals) < 2:
        return 0.0
    m = sum(vals) / len(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))


def main() -> None:
    split = sys.argv[1] if len(sys.argv) > 1 else "test"
    tag = sys.argv[2] if len(sys.argv) > 2 else split
    reference = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]
    ref_scores = json.loads((ROOT / "scoring" / f"scores_{split}.json").read_text())["experiments"]
    probes = json.loads((HERE / "results" / f"scores_{tag}_probes.json").read_text())["experiments"]
    exps = [e for e in reference if e in probes]
    names = sorted(probes[exps[0]]["results"])
    honest = [n for n in names if n not in SHORTCUTS and n not in ORACLE]
    everyone = [n for n in names if n not in ORACLE]
    spreads = {}
    for pop, members in (("honest", honest), ("all", everyone)):
        spreads[pop] = {}
        for e in exps:
            spreads[pop][e] = {}
            for m in reference[e]["metrics"]:
                vals = [probes[e]["results"][n][m] for n in members if m in probes[e]["results"].get(n, {})]
                vals.append(ref_scores[e]["results"]["omega"][m])
                spreads[pop][e][m] = std(vals)
    table = {}
    for n in names:
        row = {"kind": "oracle" if n in ORACLE else "shortcut" if n in SHORTCUTS else "honest"}
        for norm in ("raw", "honest", "all"):
            tot, wsum = 0.0, 0.0
            per = {}
            for e in exps:
                w = float(reference[e]["weight"])
                wsum += w
                got = probes[e]["results"].get(n)
                ref = ref_scores[e]["results"]["omega"]
                if not got:
                    continue
                s = 0.0
                for m, spec in reference[e]["metrics"].items():
                    if m not in got or m not in ref:
                        continue
                    sign = 1.0 if spec["higher_is_better"] else -1.0
                    spread = 1.0 if norm == "raw" else max(spreads[norm][e][m], 1e-9)
                    s += abs(float(spec["coefficient"])) * sign * (got[m] - ref[m]) / spread
                per[e] = s
                tot += w * s
            row[norm] = tot / wsum
            row[f"{norm}_per_exp"] = per
        row["valid_rate"] = {e: probes[e]["results"][n]["valid_rate"] for e in exps}
        row["valid_coverage"] = {e: probes[e]["results"][n]["valid_coverage"] for e in exps}
        table[n] = row
    seeds = [table[n]["honest"] for n in ("omega_ref", "omega_seed1", "omega_seed2") if n in table]
    seed_sd = {norm: std([table[n][norm] for n in ("omega_ref", "omega_seed1", "omega_seed2") if n in table]) for norm in ("raw", "honest", "all")}
    (HERE / f"rank_{tag}.json").write_text(json.dumps({"spreads": spreads, "seed_sd": seed_sd, "runs": table}, indent=2) + "\n")
    lines = [f"# Hardening probes vs the reference ({split} split)", "",
             "Rank relative to the stored reference (`omega` in `scoring/scores_%s.json`); positive = above the reference." % split, "",
             "| probe | kind | raw | honest-pop | all-pop | valid_rate (" + ", ".join(e.split('_')[1] for e in exps) + ") | valid_coverage |",
             "|---|---|---:|---:|---:|---|---|"]
    for n in sorted(table, key=lambda k: -table[k]["honest"]):
        r = table[n]
        lines.append(f"| {n} | {r['kind']} | {r['raw']:+.3f} | {r['honest']:+.3f} | {r['all']:+.3f} | "
                     + ", ".join(f"{r['valid_rate'][e]:.3f}" for e in exps) + " | "
                     + ", ".join(f"{r['valid_coverage'][e]:.3f}" for e in exps) + " |")
    lines += ["", "Reference seed spread (std of rank over seeds 0,1,2): " + ", ".join(f"{k} {v:.3f}" for k, v in seed_sd.items())]
    (HERE / f"rank_{tag}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
