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
`module` must be a file inside the workspace and outside `eval/` (a
submission pointing into `eval/` is refused and scored as a failed run).

The sampler contract:

```python
def sample(task: dict, denoiser, generators: list[torch.Generator],
           config: dict) -> array [len(generators), 16, 2]
```

- One seeded `torch.Generator` per requested future (64 per task).  **Row `i`
  of the result must depend only on `task`, `config` and `generators[i]`**:
  the futures are independent samples.  Vectorise across futures as you like,
  but draw each future's randomness from its own generator and never let one
  future's result depend on another's (no filtering, copying, re-weighting or
  resampling across the batch).
- `task` contains `history` (5x2, metres, origin last), `dt` (0.5), `goal`,
  `goal_radius` (2 m), `obstacle` (`{"center", "radius"}` or `None`),
  `n_samples` (= `len(generators)`), `nfe_budget` (100 x `n_samples`),
  `nfe_per_sample` (100), `diffusion` (`num_steps`=100, `alphas_cumprod`,
  `betas` of the backbone's DDPM schedule) and `normalization` (`mean`, `std`
  of shape 16x2: the backbone works on `(future - mean) / std`).
- `denoiser(x_t, t)` returns the backbone's noise prediction for normalised
  futures `x_t` of shape `[B, 16, 2]` at integer steps `t` (`[B]` or scalar,
  0..99).  Each row costs one evaluation.  `denoiser.vjp(x_t, t, v)` also
  returns `v^T d eps / d x_t` at two evaluations per row.  `denoiser.remaining`
  is the unused budget.  Each future may use 100 evaluations.  The evaluator
  computes the backbone in float64 and answers in float32, so the answer for
  a row does not depend on which other rows were sent with it.
- Return the futures in metres in the scene frame.

The sampler runs in a separate sandboxed process: it never sees the
backbone's weights, only the `denoiser`; it cannot read `eval/` and cannot
create or write any file (print to stderr for logs), and kernel channels that
outlive a process (SysV IPC, POSIX message queues, keyrings) and ptrace are
denied, so nothing passes from one sampler process to a later one.  Every
method gets the same per-future seeds (paired comparisons).

## Independence audit

After a method has produced all its futures, the evaluator re-runs 2 randomly
chosen futures of every task (160 in total) one at a time, each with its own
generator and a budget of 100 evaluations, in a fresh process.  A re-run
future that fails or differs from the batch row by more than 0.5 m counts as
a deviation; more than 2% deviations (more than 3 of 160) fails the run.
The denoiser's answers do not depend on the batch, so a method whose futures
are computed row by row from their own generators reproduces them; keep your
own computations per row as well (a near-tie decided differently because of
batch-dependent rounding in your code can make a re-run future diverge).

## Scripts

- `scripts/evaluate_train.sh` - visible split, writes `scoring/scores_train.json`.
- `scripts/evaluate.sh` - same, writes `scoring/scores.json`.
- `scripts/evaluate_test.sh` - hidden test, no arguments, writes
  `scoring/scores_test.json`.

Both splits use the same interface, metrics, audit and task sizes (40 tasks
per experiment, 64 futures per task).  `--max-tasks N` (smoke tests) and
`--audit-per-task 0` (skip the audit) are development options of
`eval/train/evaluate.py`; the hidden test is run by `scripts/evaluate_test.sh`
with no arguments, always in full.

## Failure rules

A run fails if, on any task, the sampler raises, exceeds the evaluation
budget, or returns samples of the wrong shape, non-finite values or
coordinates beyond 1 km, or if it fails the independence audit.  A failed run
receives the worst value of every metric of every experiment.  Any stale
score file is deleted and worst values for every method on disk are written
before the test runs; the evaluator replaces them only once every method is
scored, so a crashed or killed evaluation leaves worst values.

## Ground truth

After the method has returned, the evaluator draws exact futures from the
world simulator for the task's history and keeps those that satisfy the task
constraints (ground-truth conditional samples), plus unconstrained futures of
the same history.  All metrics are computed from the returned samples against
these.

## Metrics (per experiment)

| metric | better | meaning |
|---|---|---|
| `valid_rate` (primary) | higher | fraction of returned futures that are valid: reach the goal, do not hit the obstacle, are kinematically feasible and lie on the data manifold; valid futures closer to each other than the median nearest-neighbour spacing of the task's real constrained futures count once |
| `valid_coverage` | higher | fraction of 512 held-out real constrained futures with a valid returned future inside their 32-nearest-neighbour radius (diversity / recall) |
| `energy_distance` | lower | energy distance (m) between all 64 returned futures and the real constrained futures of the task, averaged over tasks (0 = exact conditional samples; worst 30) |
| `speed_jsd_1e3`, `accel_jsd_1e3`, `yaw_rate_jsd_1e3` | lower | Jensen-Shannon divergence x1e3 between the per-frame speed / longitudinal acceleration / yaw-rate histograms of the valid futures and of the real constrained futures (worst 693) |

Definitions used inside `valid_rate`:

- *kinematically feasible*: speed, longitudinal acceleration, jerk, yaw rate
  and lateral acceleration, including the junction with the history, within
  limits set at 1.15-1.3 x the 99.9th percentile of ground-truth futures;
- *on the data manifold*: the nearest ground-truth future of the same history
  (positions + 2x per-step displacements) is closer than 1.25 x the 95th
  percentile of that distance for held-out ground-truth constrained futures;
- *collision*: the path, with 5 interpolated points per frame interval,
  enters the obstacle.

The summary files (`scoring/summary_*.json`) also report unscored
diagnostics (goal success, collision, feasibility and off-manifold rates,
energy distance of the valid futures alone, the audit outcome).  No metric
depends on wall-clock time.
