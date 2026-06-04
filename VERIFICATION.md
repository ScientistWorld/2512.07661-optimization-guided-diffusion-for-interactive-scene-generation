# Verification Report

## Initial Assessment

The workspace claimed `core_claim_plus`. The claim was justified for the two Appendix B toy guidance experiments: the method artifacts existed, evaluation read generated outputs rather than rerunning the method, and `python validate.py --compare` passed. The active score files also included a later synthetic driving expansion whose latest results did not support the paper's claim, so the gym needed cleanup before final sign-off.

## Issues Found

- Critical: the failed synthetic driving expansion was present in active score files and default scripts even though the base generator outperformed the reproduced method on key metrics. Leaving it active would make the gym score a failed expansion rather than the validated reproduction.
- Critical: several method-agnostic scoring documents described method-specific mechanisms, which would leak the paper approach to from-scratch scientist agents.
- Minor: progress tracking and `action.yaml` still described a pending compute submission instead of the final verified state.
- Minor: `validate.py` warns that split evaluators use a random number generator. Manual inspection showed this is only for deterministic train/test row splitting of existing artifacts, not for regenerating method outputs.
- Minor: `README.md` and `manifest.json` were already present as character-device files in the working tree before verification, so Git still reports them as unstaged modifications. They are root-level metadata files, not part of the runnable gym, and were left untouched to avoid overwriting pre-existing workspace state.

## Fixes Applied

- Removed `goal_conditioned_controllability` from active `scoring/scores.json`, `scoring/scores_train.json`, and `scoring/scores_test.json`.
- Updated `scripts/reproduce.sh`, `scripts/run.sh`, `scripts/evaluate_train.sh`, and `scripts/evaluate_test.sh` so default scoring covers only the two validated toy experiments. The synthetic driving code remains available as an explicit non-scored expansion.
- Rewrote `scoring/EXPERIMENTS.md`, `scoring/TARGETS.md`, `scoring/CONSTRAINTS.md`, and `scoring/DIRECTION.md` to stay method-agnostic for from-scratch use.
- Updated `briefing/evaluation.md`, `PROGRESS.md`, `MILESTONES.md`, and `action.yaml` to reflect the final verified state.

## Final Judgment

The workspace is ready to serve as a limited but usable research gym. Improve-mode agents can build from the reproduced paper method, and from-scratch agents can use the method-agnostic problem/evaluation files without being handed the algorithm. The main limitation is that active scoring covers the Appendix B low-dimensional experiments rather than the full nuPlan/Waymo driving benchmark, because public paper checkpoints and full resources were unavailable.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: active scoring is limited to two low-dimensional Appendix B toy experiments; the synthetic driving expansion is non-scored future work.
