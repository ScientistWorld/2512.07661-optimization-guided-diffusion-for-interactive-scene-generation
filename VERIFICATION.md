# Verification Report

## Assessment

- **Milestone:** `core_claim_plus`.
- **What the code implements:** `method/omega/sampler.py` implements the paper's KL-bounded re-anchoring of each DDPM reverse step (Eq. 8/A9), with an exact trust-region solve. It is not a surrogate.
- **What the gym scores:** whether constrained samples become valid far more often, and whether they stay distributed like exact conditional samples. Both are scored on a hidden test world and backbone.

## Checks (final job `34c6f847-005`)

- **Smoke assertions passed:**
  - the sandbox reports `landlock-abi6+no-writes+no-tcp+scoped+no-ipc`;
  - honest methods have 0 audit deviations;
  - batch-interacting probes fail the audit;
  - read, write and IPC attacks are blocked;
  - failures score the worst values.
- **Official runs:**
  - Official train and hidden test ran from the final code.
  - A forged `scores_test.json` was replaced.
  - A test run killed after 60 s left the worst values everywhere.
- **Probe ranks:** all test probes and a train subset were ranked (`redteam/hardening/rank_test.md`, `rank_train_subset.md`):
  - every shortcut scores at or below −5.8 raw;
  - better variants score +1.1 to +1.8 raw, against a seed sd of 0.11.
- **Validators:** `python validate.py` and `python validate.py --post-design` pass. The only warnings are the expected "evaluator uses an RNG" heuristics.

## Final judgment

- Ready for gym use: yes.
- Confidence: medium-high.
- Key limitation: single-vehicle, scaled-down setting without the Rolling-Zero phase. See `HARDENING.md`.
