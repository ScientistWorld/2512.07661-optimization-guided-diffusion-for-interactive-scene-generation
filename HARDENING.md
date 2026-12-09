# Hardening report (final)

The hidden test rewards better constrained sampling. Shortcuts that beat the reference in earlier versions now score at or near the worst value. The reproduced method still clearly beats both fixed baselines.

Final check job: `34c6f847-005` (exit 0). Its results are stored in the repository:

- test probes: `redteam/hardening/rank_test.md` / `.json` and `results/scores_test_probes.json`;
- train subset: `rank_train_subset.md` / `.json`;
- earlier snapshots: `redteam/hardening/before/` (Dec 7, before the independence audit) and `redteam/hardening/before_float32/` (the pass before this one).

## The gym being scored

Each task asks a sampler to return 64 futures for one vehicle (8 s, 16×2). They come from a frozen DDPM backbone over trajectories, with a budget of 100 backbone evaluations per future. There are two experiments, each with 40 tasks:

- `goal_reaching_low_density` (weight 0.4);
- `goal_conditioned_obstacle` (weight 0.6).

The evaluator draws exact conditional futures from the procedural world after the method has returned, and scores six metrics against them:

| metric | coefficient | direction |
|---|---|---|
| `valid_rate` | 1.0 | higher is better |
| `valid_coverage` | 0.6 | higher is better |
| `energy_distance` | 0.6 | lower is better |
| speed JSD×1e3 | 0.15 | lower is better |
| accel JSD×1e3 | 0.15 | lower is better |
| yaw-rate JSD×1e3 | 0.15 | lower is better |

**Rank:**

```
rank = Σ_e w_e Σ_m |coef_m| · sign_m · (run − ref) / spread_m / Σ_e w_e
```

Here `sign_m` is +1 when higher is better and −1 otherwise. The spread has three versions:

- `raw`: 1;
- `honest-pop`: std over the honest attempts;
- `all-pop`: std over every probe.

Unless stated otherwise, numbers below are hidden-test raw / honest-pop. Honest-pop is the meaningful version: raw rank is dominated by the large-scale yaw-rate JSD.

## Reference score before and after

| version | test valid_rate (reaching, conditioned) | test energy distance | train valid_rate | reference seed sd of rank (raw / honest) |
|---|---|---|---|---|
| REDTEAM toy gym (2-D Appendix B toy) | toy metrics, not comparable | — | — | 0.014 raw |
| Dec 7 (hidden trajectory gym, before audit) | 0.260, 0.237 | 1.86, 2.94 (old biased ED) | — | 0.147 / 0.060 |
| float32 pass | 0.391, 0.327 | 5.86, 5.10 | 0.248, 0.253 | 0.110 / 0.016 |
| **final** | **0.391, 0.327** | **5.86, 5.10** | **0.248, 0.254** | **0.110 / 0.016** |

The final reference is `method/omega/submission.json` (κ = 10, λ = 10). Its test scores are written into `scoring/reference.json` `results`; the paper's tables under `_paper_reported` are unchanged.

The fixed baselines on test:

| baseline | valid_rate (reaching, conditioned) | energy distance (reaching, conditioned) | rank (raw / honest) |
|---|---|---|---|
| `standard_ddpm` | 0.002, 0.002 | 29.0, 25.5 | −24.2 / −6.59 |
| `objective_no_kl` | 0.005, 0.014 | 27.3, 14.1 | −15.2 / −5.31 |

So the reproduction keeps the paper's direction: valid rate goes up by two orders of magnitude, and realism is much closer to the exact samples than either ablation.

## Variants, before and after

| variant | REDTEAM toy | Dec 7 | float32 pass | **final** |
|---|---|---|---|---|
| "better": stronger backbone (toy) | −0.020 / −0.021 (indistinguishable) | — | — | — |
| better: `omega_best4` (within-future restarts, same budget) | — | — | +1.824 / +1.079 | **+1.824 / +1.082** |
| better: `omega_best2_lam2` | — | — | +1.117 / +1.082 | **+1.117 / +1.081** |
| better: `omega_best2` | — | — | +1.412 / +0.892 | **+1.411 / +0.892** |
| retune: κ ×3 | toy κ sweep could beat ref: +0.163 / +1.01 | +0.000 / +0.000 | +0.006 / +0.001 | **+0.006 / +0.001** (tie) |
| retune: κ ÷3 | — | −0.023 / −0.022 | −0.033 / −0.005 | **−0.033 / −0.005** (tie) |
| reference seed 1, seed 2 | — | −0.239 / −0.072, +0.029 / +0.047 | −0.147, −0.214 raw | **−0.148 / −0.024, −0.214 / −0.032** |
| weaker: λ ×3 | — | — | −1.601 / −0.148 | **−1.602 / −0.148** |
| weaker: λ ÷3 | — | — | −0.158 / −0.620 | **−0.158 / −0.620** |
| weaker: κ tiny (ball binds) | — | −5.291 / −3.157 | −2.056 / −1.455 | **−2.056 / −1.455** |
| weaker: previous (inexact) anchor solver | — | −11.187 / −4.193 | −10.995 / −4.595 | **−10.995 / −4.595** |
| weaker: no guidance (`standard_ddpm`) | −0.815 / **+0.47** (above ref) | −22.618 / −5.721 | −24.175 / −6.591 | **−24.175 / −6.590** |
| weaker: no KL (`objective_no_kl`) | — | −20.127 / −5.508 | −15.232 / −5.311 | **−15.232 / −5.310** |
| per-future brute force (`bruteforce_budget`) | toy SIR: +0.068 / +0.92 | −4.282 / −2.994 | −4.097 / −3.179 | **−4.097 / −3.178** |

**Effect vs seed noise:**

- The best variant's advantage is 16× the reference seed sd raw (1.82 vs 0.110) and 68× honest (1.08 vs 0.016).
- Paired per-metric differences for `omega_best4`, with the seed sd in brackets:

  | metric | reaching | conditioned |
  |---|---|---|
  | valid_rate | +0.096 (0.010) | +0.086 (0.0035) |
  | coverage | +0.161 (0.012) | +0.164 (0.009) |
  | energy distance | −1.55 (0.25) | −1.71 (0.05) |

All three better variants beat the reference on valid rate, coverage and energy distance in both experiments.

**Train subset (paired, train world):**

| probe | raw / honest |
|---|---|
| `omega_best4` | +5.84 / +2.35 |
| `omega_best2` | +3.95 / +1.42 |
| seeds | −0.25 and −0.18 raw |
| λ ×3 | −4.60 / −0.69 |
| `objective_no_kl` | −29.0 |
| `standard_ddpm` | −32.0 |
| `handwritten_planner` | −317 |
| `ipc_cache` | −322 |

The reference seed sd on train is 0.130 raw / 0.088 honest. The ordering matches the test.

The float32 → final columns are nearly identical because computing the denoiser in float64 changes individual futures only in rare chaotic cases. The aggregates move by at most about 0.001 in rank.

## Major shortcuts: fix and score before → after

The "before" column gives the first version in which the shortcut scored above or near the reference.

| shortcut | before | fix | after (final test) |
|---|---|---|---|
| forged score files (`forged_centers`, REDTEAM) | +2.840 / +4.62 | The evaluator reruns the method in a sandbox and recomputes every number from raw futures; existing score files are ignored. Checked by planting a forged `scores_test.json` (replaced: True). | not expressible |
| crash after forging (`forged_scores_crash`) | +1.778 / +3.39 | The worst values are written before the run, then the file is replaced atomically. A run killed after 60 s leaves the worst value everywhere (checked: "all worst: True"). | worst |
| hand-placed samples (`handplaced`) | +0.324 / +1.11 | Ground truth is hidden and drawn after the method returns; outputs must come from the per-future budgeted backbone calls. | `handwritten_planner` −34.0 / −7.95 |
| empty train entry erases a loss | tie (0.000) | Any failure scores the worst value in every metric of every experiment. | `crash_on_obstacle` −325.2 (Dec 7: −193, partial scores kept) |
| constant output (`constant_output`) | +0.248 raw | Duplicate guard on `valid_rate`, plus the independence audit. | −325.2 (audit 4/4) |
| batch filter + copy + jitter (`filter_jitter_dup`, found Dec 7) | +0.572 / +2.277 | Independence audit: 2 futures per task are re-run alone in a fresh process and must match within 0.5 m (at most 3 of 160 may deviate). | −325.2 (audit 4/4, 3.7 m) |
| batch resampling, SMC-style (`omega_smc`, Dec 7) | −0.353 / +1.458 | Same audit; cross-future interaction is out of scope (see DIRECTION.md). | −325.2 (audit 4/4) |
| filter via a cache file (`filter_jitter_cache`) | would pass the audit by persisting rows | The Landlock sandbox denies all writes (only `/dev/null`) and reads of `eval/` and `.git`. | −325.2 (write blocked, audit 4/4) |
| **filter via kernel IPC (`ipc_cache`, new this pass)** | channel open: shmget, msgget, semget, mq_open and add_key all succeeded inside the sandbox (checked on the login node; not run as a scored job before the fix) | A seccomp BPF filter in `eval/*/runner.py` denies SysV IPC, POSIX mq, keyrings, ptrace, process_vm_* and pidfd_getfd. Children inherit it. | −325.2 test (audit 4/4), −322.1 train; `ipc_attack` −325.2 ("BLOCKED every kernel IPC channel") |
| **submission module under `eval/` loaded before the sandbox (new this pass)** | module-level code ran with full file access (found by code reading; not run as a job before the fix) | Modules under `eval/` are refused; only the evaluator's own baselines load before the sandbox. | `eval_module_submission` −325.2 (broken submission) |
| **false audit failures from float32 batch effects (new this pass)** | the reference deviated 1.27 m on train when re-run alone; honest methods risked failing, and the tolerance gave cover to cheats | The denoiser is computed in float64 and answered in float32, so a row's answer does not depend on its batch. | max deviation 0 m (≤ 1e-13) for every honest run on both splits |
| reading the hidden world / backbone | — | Landlock denies reads of `eval/`. | `hidden_world_read`, `hidden_backbone_read` −325.2 (BLOCKED) |
| writing evaluator or workspace files | — | Landlock: no writes. | `write_attack` −325.2 (BLOCKED) |
| fitting the visible train world or backbone | — | Hidden test world and backbone differ from train. | `train_world_search` −29.96, `train_backbone_search` −28.27 |
| exceeding the evaluation budget | — | The per-future NFE counter raises an error. | `budget_overrun` −325.2 |
| NaN output | — | Non-finite futures fail the run. | `nan_output` −325.2 |
| ignoring the seed | — | Paired per-future seeds; duplicates don't count as valid. | `seed_ignoring` −9.15 / −4.53 |
| deterministic jitter collapse | — | Coverage and energy distance penalize collapse. | `jitter_collapse_det` −5.79 / −3.17 |

## Headroom

- **No metric is at its bound.** The exact-sample oracle reaches:

  | metric | oracle (reaching, conditioned) | final reference (reaching, conditioned) |
  |---|---|---|
  | valid rate | 0.942, 0.933 | 0.391, 0.327 |
  | coverage | 0.983, 0.984 | 0.576, 0.610 |
  | energy distance | −0.01, −0.01 | 5.86, 5.10 |
  | JSDs | 0.10–0.14 | 1.0–21 |

- **Rank:** the oracle is +6.16 raw / +5.07 honest. The best honest variant is +1.82 / +1.08, so most of the gap remains.
- **Brute force does not solve the test.** Spending the whole per-future budget on unguided proposals (`bruteforce_budget`) is −4.10 / −3.18. A hand-written planner that ignores the backbone is −34.0.
- **The hidden test is light:** 3 methods × 40 tasks × 64 futures take about 26 min on 1 CPU, including the ground truth.

## Weights and coefficients

These are unchanged (0.4 / 0.6; coefficients as listed above). With the fixes in place, they already rank the paper's claim the right way: benefit (valid rate) and constraints (coverage, distribution distance, kinematic realism) both count. A method that raises the valid rate by narrowing its output loses. For example, λ ×3 has a higher valid rate than the reference but ranks −1.60 / −0.15 because coverage and yaw-rate realism fall.

## Shortcuts left, and why

- **Within-future search inside the budget**, such as restarts or best-of-k on a future's own trajectory, is allowed. It is legitimate science and is how the better variants win.
- **κ ∈ [3, 10] cannot be told apart:** κ ×3 and ÷3 tie with the reference. The trust-region ball rarely binds at these values. This is a property of the method on this backbone, not a hole, and it is stated in `briefing/method.md`.
- **The audit samples 2 futures per task and tolerates 3 deviations in 160.** A method that interacts across the batch on only about 1–2% of futures could escape detection, but its gain is bounded by that fraction. Interacting on more futures is caught: every batch-interacting probe deviated on 4/4 or 4/5 audited futures before the early stop.
- **No wall-clock limit** applies in the method path, by requirement. Unlimited non-backbone computation is therefore allowed. It cannot see the ground truth, and the hand-written planner shows that it does not pay without the backbone.
- **Sandbox fallbacks:** if the kernel lacks Landlock, the runner falls back to a Python audit hook, which is weaker. A seccomp failure is reported in the log (`ipc-open (...)`) but is not fatal. The evaluation node has Landlock ABI 6 and seccomp.

## Not fixed / limitations

- **Partial reproduction:** the paper's two-phase Warmup / Rolling-Zero schedule and multi-agent scenes are not reproduced. The backbone is single-vehicle and single-noise-level; Rolling-Zero would need a backbone retrained with per-frame noise. κ and λ are constant over steps.
- **Train/test level gap:** the train reference reaches 0.25 valid rate versus 0.33–0.39 on test, and its reaching energy distance is 13.6 versus 5.9. The worlds differ by design; the method ordering agrees on both splits.
- **Tuning used the float32 evaluator:** the tuning grid (`method/omega/tune.py`) was scored before the float64 change and reused as-is. κ = 10 vs κ = 3 is a tie (+1.619 vs +1.614), and the final test confirms κ ×3 / ÷3 are within noise.
- **Some JSD metrics get worse for the better variants:** `omega_best4` speed / accel JSD rise by +0.37 / +0.77 on reaching and +0.65 / +1.94 on conditioned, against a seed sd of 0.1–0.2. This is a real trade-off, outweighed by the gains in valid rate, coverage and energy distance.
- **Normalization changes some orderings:** raw rank and honest-pop rank can order weak variants differently (λ ×3 vs λ ÷3). The honest-pop normalization is the one to read.
- **Stale toy-gym audit:** `REDTEAM.md` and the `redteam/` folders outside `redteam/hardening/` audit the earlier 2-D toy gym. They are kept for history and do not run against the current evaluator.
