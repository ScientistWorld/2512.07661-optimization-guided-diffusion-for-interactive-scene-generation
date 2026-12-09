# Overview

- **Paper ID:** 2512.07661
- **Title:** Optimization-Guided Diffusion for Interactive Scene Generation (OMEGA)
- **Domain:** Autonomous driving / diffusion-based scene generation / training-free guidance
- **TL;DR:** Re-anchor every reverse diffusion step of a frozen scene generator
  by a KL-bounded constrained optimisation so that generated driving scenes
  satisfy structural, behavioural and user constraints without leaving the
  learned data manifold.

## Short Summary

Diffusion scene generators produce realistic multi-agent futures but often
violate physical constraints and cannot be steered to rare, user-specified
behaviour.  OMEGA treats each reverse step as a Gaussian kernel anchored on
the model's clean-sample estimate and moves that anchor to maximise a
structured objective inside a KL trust region whose radius scales with the
step's noise level.  On nuPlan and Waymo with the Nexus backbone it raises
the scene valid rate (32% to 72% free exploration, 11% to 80% goal-conditioned)
and, with a game-theoretic extension, produces more safety-critical
interactions.  A 2-D toy (Appendix B) shows that unconstrained objective
guidance leaves the data manifold while the KL-bounded version moves samples
toward a low-density target and stays on it.

## Key Results

- Goal-conditioned controllability on nuPlan: valid rate 11% (Nexus) to 80% (Nexus-Omega).
- Removing the KL constraint collapses realism (Table 3 ablation; Appendix B toy).
- This gym reproduces the claim on a scaled single-vehicle benchmark with a
  frozen DDPM backbone, hidden test world and exact ground-truth conditional
  futures (see `scoring/EXPERIMENTS.md`).

---

# Problem Definition

## Setting

A diffusion model of vehicle motion has already been trained and is frozen.
Given the last 2 s of a vehicle's track (5 positions at 0.5 s spacing, the
current position at the origin, heading +x), it generates the next 8 s as 16
future positions.  It plays the role of a pretrained driving-scene generator:
it knows what realistic motion looks like, but it knows nothing about the task
a user wants to impose at generation time.

A task asks for futures that satisfy user constraints:

- **Goal reaching in a low-density region** (`goal_reaching_low_density`):
  the final position must lie within 2 m of a requested goal point.  Goals are
  chosen where real futures of that history rarely end (0.1-0.4% of them
  reach the goal), so plain sampling of the model almost never satisfies them.
- **Goal with an obstacle** (`goal_conditioned_obstacle`): the same, and the
  path must also stay clear of a circular obstacle placed on typical
  goal-reaching paths (again 0.1-0.4% of real futures satisfy both).

For each task a method returns 64 futures.

## What a good answer is

The ideal output is a set of independent exact samples from the *real*
distribution of futures given the observed history, conditioned on the task
constraints: futures that satisfy the constraints and still look like real
driving (realistic speed, acceleration and heading profiles, continuous with
the observed history, diverse in the way real futures are).  Satisfying the
constraints by distorting trajectories, collapsing all samples onto one path,
or ignoring the constraints all score poorly.

## Rules of the game

- The backbone may only be queried through the `denoiser` the evaluator
  passes to the method; it may not be retrained or replaced.  Each requested
  future has a budget of 100 backbone evaluations (one full 100-step reverse
  chain); exceeding the budget fails the run.
- The 64 futures of a task must be independent samples: future `i` may
  depend only on the task, the method's config and the `i`-th random
  generator the evaluator hands over.  Selecting, copying, re-weighting or
  resampling futures across the batch is outside the contract, and the
  evaluator checks it (see `evaluation.md`).
- The visible train split (`data/`) has its own world simulator, backbone and
  tasks for development.  The hidden test uses a different world with a
  different repertoire of manoeuvres, a backbone trained on that world, and
  tasks the method has never seen.  A method therefore has to work from the
  backbone it is handed, not from knowledge of the train world.
- Methods are training-free with respect to the backbone: any procedure that
  turns backbone queries into constrained samples is in scope.

---

# Method Summary (paper: OMEGA, arXiv 2512.07661)

OMEGA is a training-free guidance layer for a frozen diffusion-based scene
generator.  At each reverse step the backbone's noise prediction gives a
clean-sample estimate x~0 (Eq. 4), and the DDPM reverse kernel is a Gaussian
anchored on it, N(A_t x~0 + C_t x_t, sigma_t^2 I) (Eqs. 5-6).  OMEGA
re-anchors the kernel: it solves

    x^0 = argmax_x  lambda_t R(x) - KL(P_t(x) || Q_t(x~0))   s.t.  KL <= kappa_t

(Eq. 8), where the KL between the two equal-covariance Gaussians is
A_t^2 / (2 sigma_t^2) ||x - x~0||^2, i.e. a quadratic stabiliser plus a
Euclidean trust region of radius sqrt(2 kappa_t) sigma_t / |A_t| (Eq. A9),
and samples x_{t-1} from the re-anchored kernel.  Early, noisy steps allow
large anchor moves whose effect on x_{t-1} is small; late steps confine the
correction to a narrow ball around the model's prediction.  R(x) is a
structured objective with penalties for kinematic consistency, rule
compliance, collision avoidance, state (goal) consistency and smoothness.
The paper also uses a two-phase Warmup / Rolling-Zero noise schedule and a
game-theoretic attacker extension (OMEGA-Adv).

## What this workspace implements

`method/omega/sampler.py` implements the re-anchoring on the trajectory
benchmark, in the backbone's normalised diffusion space where the reverse
kernels live.  R = goal state-consistency penalty (quadratic, Eq. A7) +
obstacle clearance penalty ([g]_+^2 on points along the path, the
safety-circle constraint of App. C.2) + acceleration/jerk smoothness
including the junction with the observed history.  The anchor problem is
solved exactly rather than by a few gradient steps: the goal and smoothness
terms are quadratic, so each step is a trust-region subproblem (eigen-
decomposition + bisection on the ball multiplier); the obstacle term is
handled by a fixed number of Gauss-Newton iterations of that subproblem.
Every future is its own reverse chain driven only by its own generator, as
in the paper, where each scene is sampled independently.  kappa and lambda
are held constant over steps (the paper indexes them by t but gives no
schedule; the trust radius still scales with sigma_t/A_t) and are selected
on the train split by `method/omega/tune.py` (kappa = 10, lambda = 10).  At
that setting the ball constraint rarely binds: the quadratic KL stabiliser of
Eq. 8 does most of the regularising (kappa x3 or /3 changes nothing measurable,
kappa /100 and removing the KL term both fall far below).

Departures from the paper: one vehicle instead of multi-agent scenes, a small
residual-MLP DDPM trained on a procedural world instead of Nexus on nuPlan,
no Rolling-Zero phase (the backbone is trained with one noise level for the
whole future, so every step is a full-horizon Warmup-style step), and no
OMEGA-Adv experiment.  The Appendix B comparison (unguided sampling vs.
objective-only re-anchoring vs. KL-bounded re-anchoring) is reproduced by the
evaluator's two baselines against OMEGA.

---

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

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 11m | **GPU**: 0.0h
- **Jobs**: 2 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-01 18:52] - none
- Read the paper markdown and supplementary material.
- Identified OMEGA as a training-free KL-constrained re-anchoring method for diffusion sampling, with two-phase scheduling and an adversarial SE-IBR extension.
- Implemented a runnable Appendix B toy reproduction for the five-Gaussian DDPM guidance experiment and packaged evaluator/scripts, but have not yet received compute-job results.

### [2026-06-01 19:05] - method_runs
- Compute job `174c7329-adc` completed successfully with exit code 0.
- The Appendix B DDPM + objective-only + KL-constrained OMEGA pipeline ran end-to-end and wrote `outputs/toy/samples.npz` plus `scoring/scores.json`.
- Results show the expected mechanism: objective-only guidance reaches the target but leaves the manifold, while OMEGA moves toward the target and preserves the learned distribution much better.

### [2026-06-01 19:10] - core_claim
- Compute job `750a870e-9d2` completed successfully with exit code 0 using 4000 DDPM training steps and 4096 generated samples.
- OMEGA improved guidance distance over unguided DDPM by 1.308 while keeping off-manifold rate at 0.0068; objective-only guidance reached the target but had off-manifold rate 1.000.
- `python validate.py --compare` passed, including import-separation and artifact-reading checks.
- This reaches `core_claim` for the paper's Appendix B mechanism: KL-constrained re-anchoring trades off objective guidance against staying on the learned diffusion manifold.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 4 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-01 19:05] - method_runs
- The Appendix B toy DDPM and OMEGA sampler executed end-to-end in compute jobs.

### [2026-06-01 19:10] - core_claim
- The toy experiment showed that KL-constrained OMEGA moves samples toward guidance while preserving the learned manifold far better than objective-only guidance.

### [2026-06-01 19:13] - core_claim_plus
- Job `a15a2e4f-912` reproduced the Appendix B toy claim on both the original guidance point and a mirrored low-density guidance point.
- In both settings, objective-only guidance collapsed off manifold, while KL-constrained OMEGA improved guidance over unguided DDPM and preserved manifold fidelity.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 32m | **GPU**: 0.1h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 15m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 15m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 12m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 10 total (9 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 1m | **GPU**: 0.0h
- **Jobs**: 10 total (9 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 12m | **GPU**: 0.0h
- **Jobs**: 10 total (9 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 12m | **GPU**: 0.0h
- **Jobs**: 10 total (9 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 12m | **GPU**: 0.1h
- **Jobs**: 12 total (10 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 16m | **GPU**: 0.0h
- **Jobs**: 12 total (10 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 38m | **GPU**: 2.2h
- **Jobs**: 13 total (11 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 33m | **GPU**: 0.0h
- **Jobs**: 14 total (11 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 14m | **GPU**: 0.0h
- **Jobs**: 15 total (12 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 15m | **GPU**: 0.0h
- **Jobs**: 18 total (14 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
