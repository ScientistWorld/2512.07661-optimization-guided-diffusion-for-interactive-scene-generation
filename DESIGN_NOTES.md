# Train/Test Evaluation Design Notes

## Separation

- `eval/train/` and `eval/test/` are independent copies. They share no imports, and neither imports `method/` or the other split.
- The visible train world and backbone are in `data/`. The hidden test world, backbone and task seeds are only in `eval/test/`.
- `scripts/evaluate_train.sh` writes `scoring/scores_train.json`, and `scripts/evaluate_test.sh` writes `scoring/scores_test.json`. Both take no arguments and score every `submission.json` on disk, plus the two fixed baselines.

## How a method is run

- **Sandboxed child process:** each method runs in `eval/<split>/runner.py`, a child process started with `-I`. Its sandbox has:
  - Landlock: no reads of `eval/` or `.git`, no writes, no TCP;
  - seccomp: no SysV / POSIX IPC, keyrings or ptrace;
  - one thread.
- **Backbone access:** the method gets only a `denoiser` with:
  - a per-future NFE counter (100 evaluations per future);
  - float64 compute with float32 answers, so results do not depend on batch size;
  - one evaluator-seeded generator per future.
- **Independence audit:** 2 futures per task are re-run alone in a fresh process. They must match the batch output within 0.5 m, and at most 3 of 160 may deviate.
- **Scoring and failures:**
  - Ground truth is drawn after the method returns, and every metric is recomputed from the raw futures.
  - Any failure scores the worst value in every metric of every experiment. Failures include a crash, NaN output, a budget overrun, a failed audit, or a module under `eval/`.
  - The worst values are pre-written, then the score file is replaced atomically.

## Watch items

- `validate.py` warns that the evaluators "look detached from the method" because they use RNGs. This is by design: the evaluator runs the submitted sampler itself, in a sandbox, and draws the ground truth.
- The worlds intentionally differ between train and test, so absolute levels differ: the reference valid rate is 0.25 on train and 0.33–0.39 on test. Method orderings agree.
