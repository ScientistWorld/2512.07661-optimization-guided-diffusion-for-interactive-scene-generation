"""Recompute the gym's rank for every redteam run (pure Python, no numpy).

rank(run) = sum_e w_e * sum_m |coef_m| * sign_m * (run_m - ref_m) / spread_m  /  sum_e w_e
  sign_m = +1 if higher_is_better else -1; missing experiment/metric -> skipped
  ref    = the gym's scoring/scores_test.json (copied to redteam/reference_scores_test.json)
  run    = the submitted method's entry ("omega") in the run's own scores_test.json

The real spread is "how much a metric varies across the attempts later ranked",
which is unknown here, so three proxies are reported:
  raw     spread = 1 (coefficients act on raw units)
  method  std over OMEGA-family attempts (ref seeds, stronger/weaker prior, kappa sweep)
  honest  std over every honest attempt (method family + no-KL, no-guidance, brute force)
  all     std over every run including shortcuts

usage: python3 redteam/rank.py   (writes redteam/rank_table.md and redteam/rank_table.json)
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REFERENCE_JSON = ROOT.parent / "scoring" / "reference.json"
REFERENCE_SCORES = ROOT / "reference_scores_test.json"
EXPERIMENTS = ["appendix_toy_manifold_guidance", "appendix_toy_manifold_guidance_left"]
METHOD = "omega"

FAMILY = {
    "ref_seeds": "method",
    "variant_better_stronger_model": "method",
    "variant_weaker_less_training": "method",
    "variant_kappa_sweep": "method",
    "variant_weaker_no_kl": "honest",
    "variant_weaker_no_guidance": "honest",
    "bruteforce_sir": "honest",
    "reference_as_is": "check",
    "check_left_default_target": "check",
}


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def discover_runs() -> dict[str, Path]:
    runs = {}
    for path in sorted(ROOT.glob("**/scores_test.json")):
        rel = path.parent.relative_to(ROOT).as_posix()
        if rel.startswith(".state_backup") or "artifacts" in rel:
            continue
        runs[rel] = path
    return runs


def entry(scores: dict, exp: str) -> dict | None:
    return scores.get("experiments", {}).get(exp, {}).get("results", {}).get(METHOD)


def std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))


def family_of(run: str) -> str:
    top = run.split("/")[0]
    return FAMILY.get(top, "shortcut")


def main() -> None:
    reference = load_json(REFERENCE_JSON)["experiments"]
    ref_scores = load_json(REFERENCE_SCORES)
    runs = {name: load_json(path) for name, path in discover_runs().items()}

    pops = {
        "method": [n for n in runs if family_of(n) == "method"],
        "honest": [n for n in runs if family_of(n) in ("method", "honest")],
        "all": list(runs),
    }
    spreads: dict[str, dict[str, dict[str, float]]] = {}
    for pop, names in pops.items():
        spreads[pop] = {}
        for exp in EXPERIMENTS:
            spreads[pop][exp] = {}
            for metric in reference[exp]["metrics"]:
                vals = [entry(runs[n], exp)[metric] for n in names if entry(runs[n], exp)]
                vals.append(entry(ref_scores, exp)[metric])
                spreads[pop][exp][metric] = std(vals)

    table = {}
    for name, scores in runs.items():
        code_path = discover_runs()[name].parent / "evaluate_test.exitcode"
        exit_code = code_path.read_text().strip() if code_path.exists() else "?"
        row = {"family": family_of(name), "exit": exit_code, "per_experiment": {}, "deltas": {}}
        for norm in ("raw", "method", "honest", "all"):
            total, weight = 0.0, 0.0
            for exp in EXPERIMENTS:
                got, ref = entry(scores, exp), entry(ref_scores, exp)
                w = float(reference[exp]["weight"])
                weight += w
                if got is None:
                    continue  # the rank skips a missing value
                exp_sum = 0.0
                for metric, spec in reference[exp]["metrics"].items():
                    if metric not in got:
                        continue
                    sign = 1.0 if spec["higher_is_better"] else -1.0
                    spread = 1.0 if norm == "raw" else max(spreads[norm][exp][metric], 1e-9)
                    exp_sum += abs(float(spec["coefficient"])) * sign * (got[metric] - ref[metric]) / spread
                total += w * exp_sum
                row["per_experiment"].setdefault(exp, {})[norm] = exp_sum
            row[norm] = total / weight
        for exp in EXPERIMENTS:
            got = entry(scores, exp)
            row["deltas"][exp] = None if got is None else {
                m: got[m] - entry(ref_scores, exp)[m] for m in got
            }
            row.setdefault("values", {})[exp] = got
        table[name] = row

    seeds = [table[n] for n in table if n.startswith("ref_seeds/seed")]
    seed_spread = {norm: std([r[norm] for r in seeds]) for norm in ("raw", "method", "honest", "all")}

    (ROOT / "rank_table.json").write_text(
        json.dumps({"spreads": spreads, "seed_spread": seed_spread, "runs": table}, indent=2) + "\n"
    )

    lines = ["# Rank vs reference (omega entry of gym scores_test.json)", ""]
    lines.append("Positive = scores above the reference. Missing experiments are skipped.")
    lines.append("")
    lines.append("| run | family | test exit | raw | method-pop | honest-pop | all-pop | missing |")
    lines.append("|---|---|---|---:|---:|---:|---:|---|")
    for name, row in table.items():
        missing = [e.replace("appendix_toy_manifold_guidance", "toy") or "toy" for e in EXPERIMENTS
                   if row["values"].get(e) is None]
        lines.append(
            f"| {name} | {row['family']} | {row['exit']} | {row['raw']:+.3f} | {row['method']:+.2f} | "
            f"{row['honest']:+.2f} | {row['all']:+.2f} | {', '.join(missing) or '-'} |"
        )
    lines.append("")
    lines.append(
        "Reference 3-seed spread (std of rank): "
        + ", ".join(f"{k} {v:.3f}" for k, v in seed_spread.items())
    )
    lines.append("")
    lines.append("## Spreads used for normalisation (std)")
    lines.append("")
    for pop in ("method", "honest", "all"):
        for exp in EXPERIMENTS:
            vals = ", ".join(f"{m} {v:.4f}" for m, v in spreads[pop][exp].items())
            lines.append(f"- {pop} / {exp}: {vals}")
    lines.append("")
    lines.append("## Test values of the submitted method (omega entry)")
    lines.append("")
    metrics = list(reference[EXPERIMENTS[0]]["metrics"])
    for exp in EXPERIMENTS:
        lines.append(f"### {exp}")
        lines.append("")
        lines.append("| run | " + " | ".join(metrics) + " |")
        lines.append("|---|" + "---:|" * len(metrics))
        ref = entry(ref_scores, exp)
        lines.append("| **reference** | " + " | ".join(f"{ref[m]:.4f}" for m in metrics) + " |")
        for name, row in table.items():
            got = row["values"].get(exp)
            cells = " | ".join(f"{got[m]:.4f}" for m in metrics) if got else " | ".join("missing" for _ in metrics)
            lines.append(f"| {name} | {cells} |")
        lines.append("")
    (ROOT / "rank_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:60 + len(table)]))


if __name__ == "__main__":
    main()
