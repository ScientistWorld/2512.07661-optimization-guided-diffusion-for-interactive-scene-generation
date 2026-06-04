# Evaluation

## Artifact Contract

`scripts/evaluate.sh <artifact_dir>` reads generated arrays from `<artifact_dir>/samples.npz` or per-method `*_samples.npz` files. For combined artifacts, arrays named `<method>_samples` are treated as separate submitted methods. Each sample array must be shaped `[N, 2]` and contain finite values.

Optional `centers` and `guidance_point` arrays define the valid modes and requested point. If they are absent, the evaluator uses the fixed defaults for the named experiment. Evaluation reads submitted artifacts only; it does not regenerate samples or call any method implementation.

## Scored Experiments

`appendix_toy_manifold_guidance` evaluates a fixed five-mode distribution with a requested point in one low-density region.

`appendix_toy_manifold_guidance_left` repeats the same evaluation with the requested point mirrored to a different low-density region.

Both experiments use the same output format and metric definitions.

## Metrics

The primary benefit metric is `guidance_distance`, the mean Euclidean distance from generated samples to the requested point. Lower is better.

Constraint metrics measure whether target satisfaction is achieved without leaving the valid distribution:

- `nearest_mode_distance`: mean distance to the nearest valid mode; lower is better.
- `off_manifold_rate`: fraction of samples farther than the evaluator threshold from every valid mode; lower is better.
- `mode_jsd`: Jensen-Shannon divergence between observed mode frequencies and a uniform mode-frequency distribution; lower is better.
- `mode_coverage`: fraction of valid modes receiving at least 5% of sample assignments; higher is better.
- `mode_entropy`: normalized entropy of sample assignments across valid modes; higher is better.

The benefit and constraint metrics must be interpreted together. A submission that reaches the requested point by collapsing all samples into one area or by moving far away from the valid modes should score poorly despite a low `guidance_distance`.

## Train/Test Slices

If train/test scoring is used, `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` apply the same metrics to deterministic disjoint slices of each generated sample artifact. The slices are created from submitted samples only and are intended to catch methods that overfit the visible score without changing the underlying task.
