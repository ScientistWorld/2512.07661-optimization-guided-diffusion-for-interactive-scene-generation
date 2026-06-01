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

## goal_conditioned_controllability

This target evaluates goal-conditioned multi-agent driving-scene generation on the scaled synthetic road dataset included in this gym. The experiment uses the paper's goal-conditioned controllability metric family: the generated two-agent short-horizon scene should reach a feasible reference-terminal ego goal while keeping the whole scene physically plausible.

- **Primary metric**: `valid_rate_scene_pct` (higher is better).
- **Benefit metrics**: `valid_rate_scene_pct` and the goal-distance diagnostics written to `scoring/summary_synthetic_driving.json`.
- **Constraint metrics**: `collision_rate_scene_pct` and `offroad_rate_scene_pct` (lower is better), plus `kinematic_feasibility_scene_pct` (higher is better, using the documented scaled-state residual threshold in `scoring/summary_synthetic_driving.json`).
- **Methods compared**: `nexus` and `nexus_omega`, using scaled local artifacts with the same method names as the comparable paper table.
- **How to run**: `bash scripts/synthetic_driving.sh`, or `bash scripts/reproduce.sh` for toy plus driving targets, then `python validate.py --compare`.

## Success Pattern

A successful reproduction should satisfy the qualitative ordering from Appendix B: `objective_no_kl` reaches the guidance point most aggressively but collapses off manifold, while `omega` improves guidance over `standard_ddpm` and maintains much better manifold fidelity than `objective_no_kl`.

For the driving target, a useful result should improve `valid_rate_scene_pct` and the goal-distance diagnostics over the base generated scenes without increasing collisions, off-road scenes, or kinematic infeasibility enough to erase the validity gain.
