# Train/Test Evaluation Design Notes

## Checked

- Compared `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` for copy-paste mistakes. The test script now calls `eval/test/evaluate.py` and writes `scoring/scores_test.json`; the train script calls `eval/train/evaluate.py` and writes `scoring/scores_train.json`.
- Grepped for train/test cross-imports and hardcoded `METHOD_NAME` defaults. None were found.
- Checked that `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.
- Ran `bash -n` on both split scripts and parsed both split Python evaluators for syntax only.
- Ran `python validate.py --reference-only`. It passed, with two static warnings described below.

## Changed

- The split scripts now default to the active full split set: original toy guidance, mirrored toy guidance, and synthetic goal-conditioned driving. This fixes the previous coverage gap where `appendix_toy_manifold_guidance_left` existed in `reference.json` but was not enumerated by the split entrypoints.
- The synthetic train/test evaluators now score the full active metric family from artifacts: goal distance, goal success, scene and agent collision/off-road/kinematic metrics, valid scene rate, mean kinematic residual, and distributional JSDs against `init_reference`.
- The added synthetic metrics make two shortcuts more visible: generating valid but goal-irrelevant scenes, and matching the binary validity threshold while drifting away from the reference trajectory distribution.
- `scoring/reference.json` now includes required `description` fields for every metric and includes the newly emitted synthetic controllability metrics.

## Runtime Watch Items

- `validate.py --reference-only` still emits a static warning that `eval/train/evaluate.py` and `eval/test/evaluate.py` may be detached because they use `np.random.default_rng` for the deterministic half split. I checked the code path: both evaluators read `samples.npz` from the supplied artifact directory and do not regenerate method outputs. The warning appears to be a heuristic false positive, but the runner should confirm score values change when artifact contents change.
- The synthetic JSD metrics require `init_reference` in `outputs/synthetic_driving/samples.npz`. Existing artifacts contain it. Future methods should preserve that artifact key or the evaluator will fail early rather than silently score against a fabricated reference.
- No train/test scores were generated in this iteration; only static checks were run.
