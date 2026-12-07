#!/usr/bin/env python3
"""Merge the probe scores of an extra run into a split's probe file (pure Python).

    python3 redteam/hardening/merge_probes.py test test_extra

Both runs come from the same evaluator, tasks, seeds and ground-truth seeds,
so their scores are directly comparable.  Merges
redteam/hardening/results/scores_<extra>_probes.json into
scores_<split>_probes.json and outputs/hardening/summary_<extra>_probes.json
into summary_<split>_probes.json (methods already present are kept).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def merge(dst: Path, src: Path, key: str) -> list[str]:
    d, s = json.loads(dst.read_text()), json.loads(src.read_text())
    added = []
    if key == "experiments":
        for exp, entry in s["experiments"].items():
            for name, res in entry["results"].items():
                if name not in d["experiments"][exp]["results"]:
                    d["experiments"][exp]["results"][name] = res
                    added.append(name)
    else:
        for name, info in s["methods"].items():
            if name not in d["methods"]:
                d["methods"][name] = info
                added.append(name)
    dst.write_text(json.dumps(d, indent=1) + "\n")
    return sorted(set(added))


def main() -> None:
    split, extra = sys.argv[1], sys.argv[2]
    res = ROOT / "redteam" / "hardening" / "results"
    out = ROOT / "outputs" / "hardening"
    print("[merge] scores:", merge(res / f"scores_{split}_probes.json", res / f"scores_{extra}_probes.json", "experiments"))
    summ = out / f"summary_{split}_probes.json"
    if summ.exists() and (out / f"summary_{extra}_probes.json").exists():
        print("[merge] summary:", merge(summ, out / f"summary_{extra}_probes.json", "methods"))


if __name__ == "__main__":
    main()
