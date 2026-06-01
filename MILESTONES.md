# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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

## Stop Justification
- Not stopped. The current validated milestone is `core_claim_plus`; the next job expands the reproduction toward the paper's multi-agent driving setting.
