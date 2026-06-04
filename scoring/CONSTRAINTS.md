# Scientist Constraints

## Fixed Task

The active scored gym uses a fixed five-mode two-dimensional distribution and two requested target locations. Keep the distribution, target locations, sample artifact format, and evaluation thresholds fixed unless adding a separately named experiment.

## Output Contract

Methods must write generated sample artifacts under `outputs/` in the format consumed by `scripts/evaluate.sh`. Evaluation must read those artifacts; it must not train a model, regenerate the method internally, or rewrite metric definitions.

## Fair Comparison

Do not hardcode samples, change the target modes, alter the number of modes, or tune the evaluator thresholds to improve scores. Improvements should come from better generation behavior under the same task and metrics.

## Optional Driving Code

The synthetic driving code is retained as non-scored expansion material. It may be used for future work, but it is not part of the active benchmark until it produces a non-saturated baseline and a reproduced result that improves both control and validity constraints.
