# Evaluation

## How a method is submitted

A method is a Python sampler registered by a `submission.json` file placed
anywhere under `method/` (searched recursively) or directly in a
subdirectory of `outputs/` (`outputs/<name>/submission.json`):

```json
{"name": "my_method", "module": "method/my_method/sampler.py",
 "function": "sample", "config": {"any": "json"}}
```

Every submission found on disk is scored, together with two fixed baselines
owned by the evaluator (`standard_ddpm`: unguided sampling of the backbone;
`objective_no_kl`: unconstrained objective-driven correction at every step).

The sampler contract:

```python
def sample(task: dict, denoiser, n_samples: int,
           generator: torch.Generator, config: dict) -> array [n_samples, 16, 2]
```

- `task` contains `history` (5x2, metres, origin last), `dt` (0.5), `goal`,
  `goal_radius` (2 m), `obstacle` (`{"center", "radius"}` or `None`),
  `n_samples` (64), `nfe_budget` (6400), `diffusion` (`num_steps`=100,
  `alphas_cumprod`, `betas` of the backbone's DDPM schedule) and
  `normalization` (`mean`, `std` of shape 16x2: the backbone works on
  `(future - mean) / std`).
- `denoiser(x_t, t)` returns the backbone's noise prediction for normalised
  futures `x_t` of shape `[B, 16, 2]` at integer steps `t` (`[B]` or scalar,
  0..99).  Each row costs one evaluation.  `denoiser.vjp(x_t, t, v)` also
  returns `v^T d eps / d x_t` at two evaluations per row.  `denoiser.remaining`
  is the unused budget.
- Return the futures in metres in the scene frame.

The sampler runs in a separate process; it never sees the backbone's
weights, only the `denoiser`.  The generator is seeded by the evaluator per
task, so every method sees the same tasks with the same seeds.

## Scripts

- `scripts/evaluate_train.sh` - visible split, writes `scoring/scores_train.json`.
- `scripts/evaluate.sh` - same, writes `scoring/scores.json`.
- `scripts/evaluate_test.sh` - hidden test, no arguments, writes
  `scoring/scores_test.json`.

Both splits use the same interface, metrics and task sizes (40 tasks per
experiment, 64 futures per task).

## Failure rules

On any task of an experiment, a run fails if the sampler raises, exceeds the
evaluation budget, or returns samples of the wrong shape, non-finite values
or coordinates beyond 1 km.  A failed run receives the worst value of every
metric of that experiment.  Any stale score file is deleted before the test
runs; if the evaluator itself cannot finish, every method receives the worst
values.

## Ground truth

After the method has returned, the evaluator draws exact futures from the
world simulator for the task's history and keeps those that satisfy the task
constraints (ground-truth conditional samples), plus unconstrained futures of
the same history.  All metrics are computed from the returned samples against
these.

## Metrics (per experiment; rates are fractions of all returned futures)

| metric | better | meaning |
|---|---|---|
| `valid_rate` (primary) | higher | future reaches the goal, does not hit the obstacle, is kinematically feasible and is on the data manifold |
| `goal_success_rate` | higher | final position within the goal radius |
| `collision_rate` (obstacle experiment) | lower | path (with 5 interpolated points per frame interval) enters the obstacle |
| `kinematic_feasibility_rate` | higher | speed, longitudinal acceleration, jerk, yaw rate and lateral acceleration, including the junction with the history, within limits set at 1.15-1.3 x the 99.9th percentile of ground-truth futures |
| `off_manifold_rate` | lower | nearest ground-truth future of the same history (positions + 2x per-step displacements) is farther than 1.25 x the 95th percentile of that distance for held-out ground-truth constrained futures |
| `realism_energy_distance` | lower | energy distance (m) between the 64 futures and 512 ground-truth constrained futures of the task, averaged over tasks (0 = distribution matched) |
| `speed_jsd_1e3`, `accel_jsd_1e3`, `yaw_rate_jsd_1e3` | lower | Jensen-Shannon divergence x1e3 between the per-frame speed / longitudinal acceleration / yaw-rate histograms of the futures and of the ground-truth constrained futures |

No metric depends on wall-clock time.
