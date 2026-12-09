# Progress

## Current state (milestone `core_claim_plus`)

The gym is a scaled-down, hidden-test benchmark for the paper's core claim: training-free, KL-bounded guidance of a frozen diffusion model (OMEGA, Eq. 8/A9). This guidance raises the rate of valid constrained samples while keeping them realistic.

- **Backbones and worlds:**
  - The backbones are frozen 100-step DDPMs over single-vehicle 8 s futures (16×2), conditioned on the observed history.
  - Visible train: `data/traj_world.py` and `data/assets/`.
  - Hidden test: `eval/test/world.py` and `eval/test/assets/`. It is unreadable by methods at test time.
- **Experiments:** `goal_reaching_low_density` (weight 0.4) and `goal_conditioned_obstacle` (weight 0.6). Each has 40 tasks, 64 futures per task and 100 backbone evaluations per future.
- **Scoring:** against exact conditional futures, which the evaluator draws after the method returns.
  - Benefit: `valid_rate`.
  - Constraints: `valid_coverage`, `energy_distance` and the speed, accel and yaw-rate JSDs.
- **Method:** `method/omega/sampler.py` implements OMEGA:
  - an exact trust-region solve of the per-step re-anchoring problem;
  - tuned by `method/omega/tune.py` to κ = 10, λ = 10.
- **Baselines** (owned by `eval/`): `standard_ddpm` (no guidance) and `objective_no_kl` (guidance without the KL bound).
- **Entry points:** `scripts/evaluate_test.sh` and `scripts/evaluate_train.sh` take no arguments. They score every method on disk.

## Results (final code, job `34c6f847-005`)

| split | method | valid_rate (reaching / obstacle) | energy distance |
|---|---|---|---|
| test | OMEGA | 0.391 / 0.327 | 5.86 / 5.10 |
| test | `objective_no_kl` | 0.005 / 0.014 | 27.3 / 14.1 |
| test | `standard_ddpm` | 0.002 / 0.002 | 29.0 / 25.5 |
| train | OMEGA | 0.248 / 0.254 | 13.6 / 4.8 |

The exact-sample bound is about 0.94 valid rate. Better within-budget variants reach 0.49 / 0.41, which is +1.08 honest rank against a seed sd of 0.016.

See `HARDENING.md` for:

- the probe and shortcut results;
- the sandbox (Landlock + seccomp) and independence audit;
- headroom;
- limitations.

## Not reproduced

- The Warmup / Rolling-Zero two-phase schedule. It needs a per-frame-noise backbone.
- Multi-agent scenes.
- The nuPlan/Waymo scale with the Nexus backbone. The paper's numbers are kept unchanged under `_paper_reported` in `scoring/reference.json`.
