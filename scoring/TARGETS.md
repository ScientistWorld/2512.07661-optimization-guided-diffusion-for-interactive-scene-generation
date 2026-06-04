# Evaluation Targets

## appendix_toy_manifold_guidance

This target evaluates preference satisfaction under a fixed five-mode two-dimensional data distribution.

- **Primary metric**: `guidance_distance` (lower is better).
- **Benefit metric**: `guidance_distance`, measuring movement toward the requested point.
- **Constraint metrics**: `nearest_mode_distance`, `mode_jsd`, and `off_manifold_rate` (lower is better), plus `mode_coverage` and `mode_entropy` (higher is better).
- **Methods compared**: every sample set present in the generated artifact, using the reference keys `standard_ddpm`, `objective_no_kl`, and `omega` for the reproduced baseline.
- **How to run**: `bash scripts/reproduce.sh`, then `python validate.py --compare`.

## appendix_toy_manifold_guidance_left

This target repeats the same controlled evaluation with the requested point mirrored to a different low-density region.

- **Primary metric**: `guidance_distance` (lower is better).
- **Benefit metric**: `guidance_distance`, measuring movement toward the mirrored requested point.
- **Constraint metrics**: `nearest_mode_distance`, `mode_jsd`, and `off_manifold_rate` (lower is better), plus `mode_coverage` and `mode_entropy` (higher is better).
- **Methods compared**: every sample set present in the generated artifact, using the same method keys as the first target.
- **How to run**: `bash scripts/reproduce.sh`, then `python validate.py --compare`.

## Success Pattern

A strong result improves distance to the requested point while preserving valid-mode proximity, broad mode coverage, high assignment entropy, low mode-frequency divergence, and low off-manifold rate. A result that reaches the target by collapsing modes or leaving the valid distribution should score poorly on the constraint metrics.
