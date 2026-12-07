# Red-team material

- `REDTEAM.md` (workspace root) and the case folders here other than
  `hardening/` audit an *earlier* gym, a 2-D toy scored from agent-written
  sample files.  That gym has been retired; those cases no longer run.
- `hardening/` holds the probes (better/weaker variants and shortcut attempts)
  run through the current hidden test and train evaluators:
  - `samplers.py` - the probes, each a sampler under the evaluator's contract;
  - `run_hardening.py` - registers them and runs an evaluator on them;
  - `rank.py` - ranks them against the stored reference
    (`rank_<split>.md/.json`, scores in `results/`);
  - `before/` - the probe ranks of the previous hardening round (before the
    independence audit and the metric change), kept for comparison.
  See `HARDENING.md`.
