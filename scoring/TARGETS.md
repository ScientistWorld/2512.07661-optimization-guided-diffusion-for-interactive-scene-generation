# Evaluation Targets

Both targets are scored by `scripts/evaluate_test.sh` (hidden test, no
arguments) into `scoring/scores_test.json`, and on the visible split by
`scripts/evaluate_train.sh` into `scoring/scores_train.json`.  Every method
on disk is scored together with two fixed baselines (`standard_ddpm`,
`objective_no_kl`).

## goal_reaching_low_density

- **Primary (benefit) metric**: `valid_rate` (higher is better).
- **Constraint metrics**: `valid_coverage` (higher), `energy_distance`
  (lower), `speed_jsd_1e3`, `accel_jsd_1e3`, `yaw_rate_jsd_1e3` (lower).
- **Claim reproduced**: guidance with a bounded divergence from the model's
  own reverse kernel raises the valid rate far above unguided sampling and
  above unbounded objective-only guidance, while the returned futures stay
  closer to the exact conditional distribution than either.

## goal_conditioned_obstacle

- **Primary (benefit) metric**: `valid_rate` (higher is better).
- **Constraint metrics**: as above.
- **Claim reproduced**: the same ordering with an obstacle to avoid (paper
  Tables 1-2: valid rate up, realism preserved, collisions down).

## Ablation targets (fixed baselines on every run)

- `standard_ddpm`: unguided sampling; ignores the constraint (valid rate near
  0, energy distance near its worst).
- `objective_no_kl`: objective-only correction without the divergence bound;
  reaches the goal but leaves the data manifold (valid rate near 0).

## Success pattern

A better method returns more valid futures per requested future while its
futures stay diverse and distributed like the real conditional futures:
higher `valid_rate` and `valid_coverage`, lower `energy_distance` and JSDs.
The attainable bound (exact conditional samples) is about 0.94 valid rate,
0.98 coverage and 0 energy distance; the reference sits far below it
(hidden test: valid rate 0.39 / 0.33, coverage 0.58 / 0.61, energy distance
5.9 / 5.1 for reaching / obstacle; the fixed baselines stay below 0.02 valid
rate).  Its values are stored under `results` in `scoring/reference.json`.
Reaching the goal by distortion or collapse, or filtering and copying futures
across the batch, does not pay (the latter fails the independence audit).
