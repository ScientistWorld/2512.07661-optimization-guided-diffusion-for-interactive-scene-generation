# Evaluation Targets

## appendix_toy_manifold_guidance

This target reproduces the paper's Appendix B controlled toy claim: external guidance should move samples toward a low-density preference, while KL-constrained re-anchoring should preserve the learned multimodal manifold better than unconstrained objective guidance.

- **Primary metric**: `guidance_distance` (lower is better).
- **Benefit metric**: `guidance_distance`, measuring movement toward the guidance point compared with unguided DDPM.
- **Constraint metrics**: `nearest_mode_distance`, `mode_jsd`, and `off_manifold_rate` (lower is better), plus `mode_coverage` and `mode_entropy` (higher is better).
- **Methods compared**: `standard_ddpm`, `objective_no_kl`, and `omega`.
- **How to run**: `bash scripts/reproduce.sh`, then `python validate.py --compare`.

## appendix_toy_manifold_guidance_left

This target repeats the same controlled toy evaluation with the guidance point mirrored to another low-density region. It checks that OMEGA's constrained re-anchoring behavior is not tied to a single hand-picked guidance location.

- **Primary metric**: `guidance_distance` (lower is better).
- **Benefit metric**: `guidance_distance`, measuring movement toward the mirrored guidance point compared with unguided DDPM.
- **Constraint metrics**: `nearest_mode_distance`, `mode_jsd`, and `off_manifold_rate` (lower is better), plus `mode_coverage` and `mode_entropy` (higher is better).
- **Methods compared**: `standard_ddpm`, `objective_no_kl`, and `omega`.
- **How to run**: `bash scripts/reproduce.sh`, then `python validate.py --compare`.

## Success Pattern

A successful reproduction should satisfy the qualitative ordering from Appendix B: `objective_no_kl` reaches the guidance point most aggressively but collapses off manifold, while `omega` improves guidance over `standard_ddpm` and maintains much better manifold fidelity than `objective_no_kl`.
