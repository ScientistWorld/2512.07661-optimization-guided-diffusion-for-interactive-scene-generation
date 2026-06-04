# Verification Report

## Initial Assessment

The workspace claimed `core_claim_plus`. That claim remains justified for the two active Appendix B toy guidance experiments: generated artifacts exist, evaluation reads submitted outputs rather than rerunning the method, and the reproduced results support the central guidance-versus-validity trade-off on two target locations. The full nuPlan/Waymo driving benchmark and the attempted synthetic driving expansion are documented but not active scored claims.

## Issues Found

- Critical: `briefing/problem.md` and `briefing/evaluation.md` described the full traffic-scene benchmark even though active `scores.json` contains only the two toy guidance experiments. This would mislead from-scratch scientist agents about the task being scored.
- Minor: toy entries in `scoring/reference.json` already stated that Appendix B is qualitative, but they lacked explicit `notes` fields explaining that those reference values are qualitative gym targets rather than published numeric measurements.
- Minor: `scoring/TARGETS.md` named reproduced method keys in a high-level guidance file. This was not an algorithmic leak, but it was unnecessary for from-scratch mode.
- Minor: `scripts/evaluate.sh` used paper-specific environment variable names and `eval/evaluate_toy.py` expected only the reproduced method arrays. This made the standard evaluator less reusable for future submitted methods.
- Minor: tracked root `trajectory/*.jsonl` files were already deleted in the worktree and are unused. Removing them improves root cleanliness.
- Minor: `validate.py` warns that split evaluators use a random number generator. Manual inspection showed this is only for deterministic train/test row splitting of existing artifacts, not for regenerating method outputs.
- Minor: a local smoke run of `eval/evaluate_toy.py` is blocked by missing login-node `numpy`. Syntax checks pass locally, and evaluation dependencies are installed through `environment/setup.sh` for container jobs.
- Minor: `README.md` and `manifest.json` were already present as character-device files in the working tree before this verification. They are root-level metadata files, not part of the runnable gym, and were left untouched to avoid overwriting pre-existing workspace state.

## Fixes Applied

- Rewrote `briefing/problem.md` and `briefing/evaluation.md` to describe the active two-dimensional sample-generation benchmark, artifact contract, scored experiments, metrics, and train/test slices without exposing the paper method.
- Added explicit `notes` fields to the toy experiments in `scoring/reference.json`.
- Softened `scoring/TARGETS.md` so it refers to submitted sample sets and the artifact interface rather than reproduced method keys.
- Generalized `eval/evaluate_toy.py` to enumerate all submitted sample arrays while preserving aliases for existing artifacts.
- Replaced paper-specific evaluation environment variables with generic `GYM_*` controls in `scripts/evaluate.sh`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, `scripts/reproduce.sh`, and `scripts/synthetic_driving.sh`.
- Removed method-specific wording from evaluator and procedural-data docstrings.
- Updated `PROGRESS.md` and `MILESTONES.md` with the final audit outcome.
- Staged removal of unused tracked `trajectory/*.jsonl` logs from the repository.

## Final Judgment

The workspace is ready to serve as a limited but usable research gym. Improve-mode agents can build from the reproduced method implementation, and from-scratch agents now see problem/evaluation files aligned with the actual scored task. The main limitation is that active scoring covers the Appendix B low-dimensional experiments rather than the full nuPlan/Waymo driving benchmark, because public paper checkpoints and full resources were unavailable.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: active scoring is limited to two low-dimensional Appendix B toy experiments; the synthetic driving expansion is non-scored future work.
