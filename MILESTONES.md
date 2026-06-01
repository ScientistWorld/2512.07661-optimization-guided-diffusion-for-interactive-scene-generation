# Reproduction Milestones

**Current: core_claim**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

### [2026-06-01 18:52] - none
- Read the paper markdown and supplementary material.
- Identified OMEGA as a training-free KL-constrained re-anchoring method for diffusion sampling, with two-phase scheduling and an adversarial SE-IBR extension.
- Implemented a runnable Appendix B toy reproduction for the five-Gaussian DDPM guidance experiment and packaged evaluator/scripts, but have not yet received compute-job results.

### [2026-06-01 19:05] - method_runs
- Compute job `174c7329-adc` completed successfully with exit code 0.
- The Appendix B DDPM + objective-only + KL-constrained OMEGA pipeline ran end-to-end and wrote `outputs/toy/samples.npz` plus `scoring/scores.json`.
- Results show the expected mechanism: objective-only guidance reaches the target but leaves the manifold, while OMEGA moves toward the target and preserves the learned distribution much better.

### [2026-06-01 19:10] - core_claim
- Compute job `750a870e-9d2` completed successfully with exit code 0 using 4000 DDPM training steps and 4096 generated samples.
- OMEGA improved guidance distance over unguided DDPM by 1.308 while keeping off-manifold rate at 0.0068; objective-only guidance reached the target but had off-manifold rate 1.000.
- `python validate.py --compare` passed, including import-separation and artifact-reading checks.
- This reaches `core_claim` for the paper's Appendix B mechanism: KL-constrained re-anchoring trades off objective guidance against staying on the learned diffusion manifold.

## Stop Justification
- Stopping at `core_claim`. The environment packages a reusable reproduction of the paper's controlled Appendix B experiment and verifies the central OMEGA computation. Full nuPlan/Waymo driving-scene reproduction remains out of scope for this run because the public Nexus checkpoint/code artifacts were not available in the paper assets.
