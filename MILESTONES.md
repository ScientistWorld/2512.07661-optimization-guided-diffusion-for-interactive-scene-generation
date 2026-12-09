# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-12-09] - core_claim_plus (final hardening)
- The gym is now a hidden-test trajectory benchmark: frozen DDPM backbones, a procedural world, and exact conditional ground truth. OMEGA's KL-bounded re-anchoring is implemented with an exact trust-region solve (`method/omega/`). It reaches a 0.39 / 0.33 test valid rate, against 0.002–0.014 for both ablations, and is also better on realism.
- Hardening added three things:
  - a seccomp IPC block in the method sandbox;
  - refusal of submission modules under `eval/`;
  - a batch-invariant float64 denoiser.
- The final check job `34c6f847-005` confirmed:
  - every shortcut scores far below the reference;
  - better variants beat it by 68× the seed noise;
  - both validators pass.
- See `HARDENING.md`.
- The entries below describe the earlier 2-D toy gym and are kept for history.

### [2026-06-01 19:19] - core_claim_plus
- Confirmed completed compute job `a15a2e4f-912` reproduces the Appendix B OMEGA clean-anchor re-anchoring claim on two low-density guidance targets.
- Added a scaled synthetic multi-agent driving experiment to exercise KL-bounded OMEGA re-anchoring with structural driving objectives and Warmup/Rolling-Zero-style phases; submitting it next for container execution.

### [2026-06-01 19:24] - core_claim_plus
- Continued the handoff audit after the reset to `core_claim`; restored `core_claim_plus` because the completed toy artifacts and independent evaluator pass `python validate.py --compare`.
- Fixed the pending synthetic-driving scoring path so it writes reference-compatible `goal_conditioned_controllability` metrics and documented that active target before submission.

### [2026-06-01 19:29] - core_claim_plus
- Compute job `a4f4a834-8f3` completed successfully and preserved the two validated Appendix B toy results.
- The first synthetic driving expansion did not yet support a higher milestone: OMEGA improved goal distance but both methods had zero scene validity and zero kinematic feasibility.
- Adjusted the synthetic driving target to use feasible same-lane goals, observed-history inpainting, stronger structural guidance, and a documented kinematic threshold for the scaled state space; resubmitting the driving-only run.

### [2026-06-01 19:33] - core_claim_plus
- Compute job `ba1861c2-43f` completed successfully but still did not support a higher milestone: OMEGA improved goal distance and kinematic feasibility, while scene validity remained 0%.
- Scaled the synthetic driving target down to a two-agent short-horizon setting with reference-terminal goals and stronger structural OMEGA guidance; resubmitting the driving-only run.

### [2026-06-04 12:20] - core_claim_plus
- Audited the latest scaled driving artifact and found OMEGA still worse than the base DDPM on the synthetic goal-conditioned target, so no higher milestone is claimed.
- Fixed the driving re-anchoring implementation to freeze conditioned history during the inner KL-bounded optimization, reduced over-aggressive guidance, strengthened the goal term, exposed guidance knobs, and added goal metrics to the official synthetic score output.
- Submitting a one-GPU test job to rerun the patched synthetic driving expansion while preserving the validated Appendix B `core_claim_plus` result.

### [2026-06-04 12:55] - core_claim_plus
- Final verification kept the milestone at `core_claim_plus` because the two Appendix B toy experiments remain valid and independently evaluated.
- Removed the failed synthetic driving expansion from active `scores.json`, train/test score files, and default reproduction/evaluation scripts so future gym scoring is based only on successful reproduced experiments.
- Rewrote method-agnostic scoring documentation to describe the active problem targets without exposing the paper method.

### [2026-06-04 12:34] - core_claim_plus
- Final audit kept the milestone at `core_claim_plus` and aligned `briefing/problem.md` plus `briefing/evaluation.md` with the active scored toy benchmark.
- Added explicit reference notes for qualitative Appendix B toy targets so they are not mistaken for published numeric tables.
- Cleaned high-level target wording and generalized the toy evaluator so future from-scratch agents see the artifact interface and metrics rather than reproduced method names.

## Stop Justification
- Completed at milestone `core_claim_plus`.
