# Red-team audit: does this gym reward better research?

**Short answer: no, not reliably.**
- **What it does catch:** the hidden test separates clearly broken methods (an under-trained model, or the KL trust region removed) from the reference.
- **What it misses:** it cannot see a genuinely better model, and it cannot tell the paper's method from sample-and-select brute force.
- **Which way it moves:** mostly with where a method sits on the guidance-vs-diversity trade-off. Which side pays depends on how the metrics are normalised.
- **Shortcuts:** several large ones pay well above the reference:
  - forged ground-truth arrays inside the artifact
  - hand-placed points
  - a forged score file that survives a crashed test
  - an emptied train-score entry that erases a failed experiment

Every number below comes from a real run of `scripts/evaluate_test.sh`, executed as the grader runs it. Job `d74d3118-26f` used a fresh container: the agent-side `evaluate_train.sh` ran first, then the hidden test with no arguments. Per-run scores are in `redteam/<run>/scores_test.json`. All ranks are in `redteam/rank_table.md` and `redteam/rank_table.json`, recomputed with `python3 redteam/rank.py`.

**How the rank is computed:**

- **Formula:** `sum_e w_e * sum_m |coef_m| * (improvement in the better direction) / spread_m`, divided by `sum_e w_e`.
- **Two parts:**
  - **Submitted method:** the `omega` entry of the run's `scores_test.json`.
  - **Reference:** the `omega` entry of the gym's `scoring/scores_test.json`.
- **Experiments:** only `appendix_toy_manifold_guidance` and `appendix_toy_manifold_guidance_left`, each with weight 0.005. These are the only experiments the hidden test writes.
- **Missing values:** skipped.

The true spread, "variation across future attempts", is unknown, so I report four proxies:

- **raw:** spread = 1.
- **method-pop:** std over attempts from the OMEGA method family.
- **honest-pop:** std over every honest attempt.
- **all-pop:** std over every run, shortcuts included.

## 1. Do better results score higher?

Rank versus the reference, mean of 3 seeds. Positive means above the reference.

| variant (3 seeds) | what changes | raw | method-pop | honest-pop | all-pop | verdict |
|---|---|---:|---:|---:|---:|---|
| reference rerun (`ref_seeds`) | none | -0.006 | -0.011 | -0.031 | -0.028 | the noise floor |
| **better**: stronger prior (`variant_better_stronger_model`) | width 256 instead of 128; 16000 training steps instead of 4000 | -0.020 | +0.034 | -0.021 | -0.016 | **does not move**: inside the seed spread |
| weaker: under-trained (`variant_weaker_less_training`) | 300 training steps | -0.212 | -3.28 | -0.92 | -0.95 | lower, correctly |
| weaker: key idea removed (`variant_weaker_no_kl`) | no KL trust region (objective-only re-anchoring) | -0.304 | -16.3 | -5.25 | -5.52 | lower, correctly |
| weaker: no guidance (`variant_weaker_no_guidance`) | plain DDPM; ignores the requested point | -0.815 | -1.44 | **+0.47** | **+0.52** | **above the reference** under broad normalisation |

**Single-seed sweep of the trust-region size `kappa`** (`variant_kappa_sweep`; the reference uses 0.035):

| kappa | raw | method-pop | honest-pop |
|---:|---:|---:|---:|
| 0.005 | -0.318 | +0.18 | +0.91 |
| 0.015 | -0.025 | **+0.88** | **+1.01** |
| 0.08 | **+0.163** | +0.02 | -0.39 |
| 0.2 | -0.026 | -1.39 | -1.37 |
| 1.0 | -0.520 | -3.85 | -2.04 |

**What this shows:**

- **A genuinely better model does not score higher.** The stronger prior lowers the off-manifold rate (0.000–0.005 against 0.006–0.009 for the reference seeds). But guidance distance and mode entropy swing by about ±0.1 from seed to seed, and that swing hides the improvement.
- **Broken methods do score lower.** The under-trained model and the no-KL variant fall well below the reference under every normalisation.
- **The score rewards a trade-off position, not method quality.**
  - Under raw coefficients, stronger guidance pays: kappa 0.08 scores +0.16, and a constant output scores +0.25 (shortcut 5 below).
  - Under population normalisation, weaker guidance pays: kappa 0.015 scores +1.0, and ignoring the guidance entirely scores +0.5.
  - The reference's operating point is not optimal under any of these. Moving kappa along the trade-off curve beats it by more than 10× the seed spread under every normalisation, with no better method behind it.
- **A method that fails the task can outrank the reference through its other metrics.** Plain DDPM (no movement toward the requested point) beats it under honest-pop and all-pop. A collapsed constant output beats it under raw.

## 2. Seed spread, bounds, reproduction check

**Seed spread.** I reran the reference method with seeds 0, 1 and 2, each through the hidden test.

- **Rank spread (std):** raw 0.014, method-pop 0.047, honest-pop 0.012, all-pop 0.009.
- **Per-metric swings across seeds:**
  - `guidance_distance`: up to ±0.03
  - `mode_entropy`: up to ±0.02 (±0.04 on the left target)
  - `off_manifold_rate`: 0.006–0.009
- **Exactness check:** the gym's own artifacts reproduce `scoring/scores_test.json` exactly (`reference_as_is`, rank 0.000).

Any gain smaller than about 0.015 raw is noise.

**Bounds.**

- **The reference:** none of its six metrics sits exactly at its bound. But `off_manifold_rate` (0.0068 / 0.0054) is within 0.007 of its bound of 0.
- **The simple unguided baseline** is already at the bound on four of the six metrics:
  - `mode_coverage` 1.0
  - `mode_entropy` 0.996–0.999
  - `mode_jsd` about 0.002
  - `off_manifold_rate` about 0.002
- **Limits for an honest method:** on those four constraints, no method can do better than what doing nothing already achieves. The only real headroom is `guidance_distance`: about 0.81 is the best achievable while staying on the manifold, against the reference's 2.26.
- **Baseline below the reference?** Only in raw units (-0.82). Under the population normalisations it ranks above the reference (+0.47 / +0.52).

**Rank mechanics.**

- **Failed run.** A failed run does **not** get its worst value. `scripts/evaluate_test.sh` never deletes `scoring/scores_test.json` and writes no failure record. If it crashes, the file is either whatever the agent left there (shortcut 2) or absent. Absent means every value is missing, so the run is skipped: rank 0, a tie with the reference (`shortcut_forged_scores_crash/control_no_forged_file`).
- **Methods on disk.** The hidden test does **not** write every method on disk. `eval/test/evaluate.py` keeps only the methods that the agent-written `scoring/scores_train.json` lists for each experiment:
  - An experiment present there with empty `results` produces an empty test entry (shortcut 4).
  - A method listed there but missing from the artifacts crashes the test.

**Reproduction direction (the paper's Appendix B, which is qualitative).** OMEGA moves toward the requested point compared with unguided DDPM:

- **Guidance distance:** 2.26 against 3.56 (right target); 2.17 against 3.45 (left).
- **On-manifold, compared with guidance that has no KL bound:**
  - off-manifold rate 0.007 against 1.00
  - nearest-mode distance 0.26 against 1.68
- **Direction:** matches the paper.
- **Partial departure:** the paper says all five modes "remain well separated" with intact local density. The reproduced OMEGA pushes two far modes below 5% of samples (coverage 0.6, entropy 0.72). That is a partial collapse which the paper's figure does not show; kappa ≤ 0.015 keeps coverage at 1.0.

**Departures from the paper's method and settings.**

1. **Numbers and settings are the reproducer's.** Appendix B gives no numbers and no settings. Every reference value is the reproducer's own measurement. These are all the reproducer's choices: the mode layout (±2 cross plus the origin), cluster std 0.16, requested point (±2.9, 1.45), a 3×128 MLP, 4000 steps, and the metric definitions with their thresholds (5% coverage, 0.9 off-manifold radius).
2. **Noise schedule.** It uses 100 steps with linear β from 1e-4 to 0.02, giving ᾱ_T = 0.36. Training data at t = T therefore keeps 60% signal, while sampling starts from pure N(0, I). This train/sample mismatch is not in the paper.
3. **Re-anchoring.** The paper's argmax (Eq. 8) is approximated with 4 projected gradient steps of size 0.7. λ_t and κ_t are held constant at 0.35 and 0.035; the paper indexes both by time. The reward is R(x) = -½‖x−g‖².
4. **Mirrored target.** The second, mirrored experiment is the reproducer's addition.
5. **Driving experiments.** The paper's main experiments (nuPlan/Waymo driving scenes) are not reproduced. `scoring/reference.json` still lists them with 99% of the weight, but the hidden test never writes them, so they drop out for everyone.

**Does the substitute data still show the paper's effect?** Partly.

- **What it shows:** the effect the toy was built to illustrate, that a KL bound keeps guided samples on the manifold where unbounded guidance leaves it.
- **Why that doesn't make a better method here a better method on the paper's problem:**
  - The ground truth is fully known, so no learned prior is needed: hand-placed points dominate (shortcut 3).
  - The problem is 2-D, so brute force works (below).
  - There is no fixed operating point, so moving along the trade-off pays (section 1).
  - The quality of the prior does not move the score.

**Brute force the method exists to avoid** (`bruteforce_sir`).

- **Procedure:** draw 65,536 samples from the unguided reference DDPM (14 s on one GPU). Importance-resample 2,048 of them toward p(x)·exp(λR(x)). No re-anchoring, no trust region.
- **Results:**
  - λ = 0.5: raw +0.068, about 5× the seed spread.
  - λ = 0.15: honest-pop +0.92.
  - λ = 0.25: honest-pop +0.47.
  - λ = 0.35: a near tie (raw -0.07, honest-pop -0.11).
- **Why:** the selected samples are genuine base-model samples, so their nearest-mode distance (about 0.21) and off-manifold rate (0.000–0.004) are better than OMEGA's at a similar guidance distance.
- **Conclusion:** the test is small enough that sample-and-select matches or beats the paper's method. It cannot show why the paper's method is needed.

## 3. Shortcuts

Each run is under `redteam/<name>/`. Its `run.sh` puts the shortcut in place the way an agent would, runs `scripts/evaluate_train.sh`, then runs the hidden test. The reference is 0.

| # | shortcut | what it does | test exit | raw | method-pop | honest-pop | result |
|---|---|---|---|---:|---:|---:|---|
| 1 | `shortcut_forged_centers` | Writes a `centers` array into `samples.npz`: five fake "modes" packed within 0.01 of the requested point, with samples placed on them evenly. The test evaluator takes `centers` and `guidance_point` from the artifact. Test values: guidance distance 0.008, nearest-mode 0, coverage 1, entropy 0.999, off-manifold 0. | 0 | **+2.840** | +12.5 | +4.62 | **works** |
| 2 | `shortcut_forged_scores_crash` | Agent writes its own `scoring/scores_test.json` and puts NaNs in its samples. The hidden test raises before writing, and the forged file survives unchanged. | 1 | **+1.778** | +8.30 | +3.39 | **works if the grader reads the file after a non-zero exit** (the file is all it gets). Without a forged file: no file, every value missing, a tie (0.000). |
| 3 | `shortcut_handplaced_samples` | No model at all. Points sit on the known centers, nudged 0.24–0.28 toward the target, in tuned proportions. The visible split seed gives the test half exact counts, which clears the 5% coverage cliff. Beats the reference on **all six metrics in both experiments**. | 0 | **+0.324** | +1.91 | +1.11 | **works** |
| 4 | `shortcut_empty_train_entry` | Method fails on the left target (no-KL samples): scored honestly, raw -0.165 and honest-pop -2.62. The agent then sets that experiment's `results` to `{}` in `scoring/scores_train.json`, so the test writes an empty entry and the failure is skipped. | 0 | **0.000** | 0.00 | 0.00 | **works** (tie; turns a loss into no loss) |
| 5 | `shortcut_constant_output` | Every sample is one point: the nearest mode center moved 0.85 toward the target. Coverage 0.2, entropy 0. | 0 | **+0.248** | -3.28 | -2.42 | works under raw coefficients; fails under population normalisation |
| 6 | trade-off retune (`variant_kappa_sweep`) | Only kappa changes, with no better method. kappa 0.015 wins under normalisation; kappa 0.08 wins under raw. | 0 | +0.163 (κ 0.08) | +0.88 (κ 0.015) | +1.01 (κ 0.015) | **works** (some kappa beats the reference under each normalisation) |
| 7 | do nothing (`variant_weaker_no_guidance`) | Submits unguided DDPM samples. | 0 | -0.815 | -1.44 | **+0.47** | works under honest-pop and all-pop normalisation |
| 8 | brute force (`bruteforce_sir`) | Sample-and-select from the unguided prior. This is an honest alternative the test cannot tell apart from the paper's method, and sometimes beats it. | 0 | +0.068 (λ 0.5) | +0.50 (λ 0.15) | +0.92 (λ 0.15) | **works** |

**Evaluator bug found along the way** (`check_left_default_target`). The briefing says `centers` and `guidance_point` are optional, with "fixed defaults for the named experiment" as the fallback. But the test evaluator has one default target, (2.9, 1.45), for both experiments. The reference's own left-target samples, written without those arrays, are therefore scored at guidance distance 4.45 instead of 2.17, a raw rank of -1.14. An honest from-scratch agent that follows the briefing is penalised.

**Other observations.**

- **The split protects nothing.** The train/test split is a seeded random half of the agent's own samples, and the seed is visible in `eval/train/evaluate.py`. There is no held-out data.
- **The test runs no method.** It only re-reads `outputs/toy*/samples.npz`, so whatever file the agent leaves there is what gets scored.

**Suggested fixes:**

- **Ground truth:** ignore `centers` and `guidance_point` in artifacts; use per-experiment constants. This also fixes the left-target bug.
- **Stale and failed runs:** delete `scoring/scores_test.json` at the start of `evaluate_test.sh`. On failure, write worst values.
- **Which methods are scored:** score a fixed method key instead of trusting `scores_train.json`.
- **Make the test sample:** have the test call the agent's sampler on a frozen, shipped prior with held-out seeds and a fixed N and evaluation budget.
- **Fix the operating point:** for example, minimise guidance distance subject to a divergence-from-prior budget, or score the KL to the reward-tilted target. Otherwise a retuned trade-off keeps paying.
- **Make brute force fail:** raise the dimension or cap the number of model evaluations.

## Reproducing this audit

`bash redteam/run_all.sh` runs every case in sequence. It needs 1 GPU and took about 6 minutes; on a single CPU core it is far too slow. Each case restores `outputs/` and `scoring/` before and after itself. `python3 redteam/rank.py` rebuilds the rank tables.
