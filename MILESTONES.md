# Reproduction Milestones

**Current: method_runs**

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

## Stop Justification
- Not stopped. Submitting a larger follow-up toy reproduction to strengthen the result before considering `core_claim`.
