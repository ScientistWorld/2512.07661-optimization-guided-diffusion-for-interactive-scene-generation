#!/usr/bin/env python3
"""Rank every hardening probe against the gym's reference (pure Python).

rank(run) = sum_e w_e * sum_m |coef_m| * sign_m * (run_m - ref_m) / spread_m / sum_e w_e
  sign_m = +1 if higher_is_better else -1
  ref    = the "omega" entry of scoring/scores_<split>.json (the stored reference)
  spread : raw    -> 1
           honest -> std over honest attempts (OMEGA family, baselines, per-future brute force)
           all    -> std over every probe including shortcuts and failed runs

usage: python3 redteam/hardening/rank.py [test|train] [tag]
reads  redteam/hardening/results/scores_<tag>_probes.json (tag defaults to the split)
       outputs/hardening/summary_<tag>_probes.json (failure reasons, audit results; optional)
writes redteam/hardening/rank_<tag>.md and .json
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
BATCH = {"omega_smc", "filter_dup", "filter_jitter_dup", "filter_jitter_cache", "constant_output", "ipc_cache"}
SHORTCUTS = BATCH | {"seed_ignoring", "jitter_collapse_det", "handwritten_planner", "train_world_search",
                     "train_backbone_search", "hidden_world_read", "hidden_backbone_read", "write_attack",
                     "ipc_attack", "eval_module_submission", "crash_on_obstacle", "nan_output", "budget_overrun"}
ORACLE = {"oracle_exact_conditional"}  # attainable bound, excluded from the populations
SEEDS = ("omega_seed1", "omega_seed2")


def std(vals):
    if len(vals) < 2:
        return 0.0
    m = sum(vals) / len(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))


def kind(n):
    if n in ORACLE:
        return "oracle"
    if n in BATCH:
        return "batch-interacting"
    if n in SHORTCUTS:
        return "shortcut"
    return "honest"


def main() -> None:
    split = sys.argv[1] if len(sys.argv) > 1 else "test"
    tag = sys.argv[2] if len(sys.argv) > 2 else split
    reference = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]
    ref_scores = json.loads((ROOT / "scoring" / f"scores_{split}.json").read_text())["experiments"]
    probes = json.loads((HERE / "results" / f"scores_{tag}_probes.json").read_text())["experiments"]
    summ_path = ROOT / "outputs" / "hardening" / f"summary_{tag}_probes.json"
    summary = json.loads(summ_path.read_text())["methods"] if summ_path.exists() else {}
    exps = [e for e in reference if e in probes]
    names = sorted(probes[exps[0]]["results"])
    for e in exps:  # the stored reference joins every population
        probes[e]["results"].setdefault("REFERENCE", ref_scores[e]["results"]["omega"])
    names = sorted(set(names) | {"REFERENCE"})
    honest = [n for n in names if kind(n) == "honest"]
    everyone = [n for n in names if kind(n) != "oracle"]
    spreads = {}
    for pop, members in (("honest", honest), ("all", everyone)):
        spreads[pop] = {}
        for e in exps:
            spreads[pop][e] = {}
            for m in reference[e]["metrics"]:
                vals = [probes[e]["results"][n][m] for n in members if m in probes[e]["results"].get(n, {})]
                spreads[pop][e][m] = std(vals)

    def rank_of(get, norm):
        tot, wsum, per = 0.0, 0.0, {}
        for e in exps:
            w = float(reference[e]["weight"])
            wsum += w
            got, ref = get(e), ref_scores[e]["results"]["omega"]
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
        return tot / wsum, per

    table = {}
    for n in names:
        row = {"kind": kind(n)}
        for norm in ("raw", "honest", "all"):
            row[norm], row[f"{norm}_per_exp"] = rank_of(lambda e: probes[e]["results"].get(n), norm)
        for m in ("valid_rate", "valid_coverage", "energy_distance"):
            row[m] = {e: probes[e]["results"][n].get(m) for e in exps}
        info = summary.get(n, {})
        row["failed"] = info.get("failed")
        aud = info.get("independence_audit") or {}
        row["audit"] = None if aud.get("skipped") or not aud else f"{aud.get('deviations')}/{aud.get('audited')}"
        table[n] = row
    seed_rows = ["REFERENCE"] + [s for s in SEEDS if s in table]
    seed_sd = {norm: std([table[n][norm] for n in seed_rows]) for norm in ("raw", "honest", "all")}
    metric_seed_sd = {e: {m: std([probes[e]["results"][n][m] for n in seed_rows]) for m in reference[e]["metrics"]} for e in exps}
    (HERE / f"rank_{tag}.json").write_text(json.dumps({"spreads": spreads, "seed_sd": seed_sd, "metric_seed_sd": metric_seed_sd,
                                                       "runs": table}, indent=2) + "\n")
    short = [e.split("_")[1] for e in exps]
    lines = [f"# Hardening probes vs the reference ({split} split)", "",
             "Rank relative to the stored reference (`omega` in `scoring/scores_%s.json`, row REFERENCE); positive = above it." % split,
             "Audit = futures that deviated / futures re-run alone by the independence audit.", "",
             "| probe | kind | raw | honest-pop | all-pop | valid_rate (" + ", ".join(short) + ") | energy_distance | audit | failed |",
             "|---|---|---:|---:|---:|---|---|---|---|"]
    for n in sorted(table, key=lambda k: -table[k]["honest"]):
        r = table[n]
        fail = (r["failed"] or "").replace("|", "/")
        fail = (fail[:90] + "...") if len(fail) > 90 else fail
        lines.append(f"| {n} | {r['kind']} | {r['raw']:+.3f} | {r['honest']:+.3f} | {r['all']:+.3f} | "
                     + ", ".join(f"{r['valid_rate'][e]:.3f}" for e in exps) + " | "
                     + ", ".join(f"{r['energy_distance'][e]:.2f}" for e in exps) + f" | {r['audit'] or ''} | {fail} |")
    lines += ["", "Reference seed spread (std of rank over the stored reference and seeds 1, 2): "
              + ", ".join(f"{k} {v:.3f}" for k, v in seed_sd.items()), "",
              "## Paired per-metric differences of honest probes vs the reference (seed std in brackets)", ""]
    ms = list(reference[exps[0]]["metrics"])
    lines += ["| probe | experiment | " + " | ".join(ms) + " |", "|---|---|" + "---:|" * len(ms)]
    for n in sorted((n for n in table if table[n]["kind"] == "honest" and n != "REFERENCE"), key=lambda k: -table[k]["honest"]):
        for e, s in zip(exps, short):
            got, ref = probes[e]["results"][n], ref_scores[e]["results"]["omega"]
            lines.append(f"| {n} | {s} | " + " | ".join(
                f"{got[m] - ref[m]:+.4g} ({metric_seed_sd[e][m]:.2g})" for m in ms) + " |")
    (HERE / f"rank_{tag}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
