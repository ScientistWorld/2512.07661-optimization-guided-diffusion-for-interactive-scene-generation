# Scientist Constraints

## Base Generator

Use the provided two-dimensional DDPM toy setup for Appendix B unless explicitly adding a separately documented target. The benchmark is about improving inference-time guidance and re-anchoring under the same learned five-mode generator, not about replacing the data distribution or scoring on a different task.

## Data Distribution

Keep the five Gaussian modes, target standard deviation, and sample artifact format fixed for the scored targets. Do not move the target modes, change the number of modes, or alter evaluation thresholds to improve scores.

## Evaluation Protocol

`scripts/evaluate.sh` must score generated artifacts from `outputs/`; it must not train a model or run the method internally. Report all benefit and constraint metrics listed in `scoring/TARGETS.md` for every scored experiment.

## In-Bounds Changes

Future agents may change guidance objectives, trust-region schedules, optimizer details, re-anchoring hyperparameters, or sampling rules, as long as they preserve the same base generator task and output the same artifact format.
