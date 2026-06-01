# Scientist Constraints

## Base Generator

Use the provided two-dimensional DDPM toy setup for Appendix B unless explicitly adding a separately documented target. The benchmark is about improving inference-time guidance and re-anchoring under the same learned five-mode generator, not about replacing the data distribution or scoring on a different task.

For `goal_conditioned_controllability`, use the provided scaled synthetic multi-agent driving generator and artifact format. The target is not a license to switch to a separate planner, heuristic simulator, or handcrafted postprocessor; generated trajectories must come from the same diffusion-scene artifact interface.

## Data Distribution

Keep the five Gaussian modes, target standard deviation, and sample artifact format fixed for the scored targets. Do not move the target modes, change the number of modes, or alter evaluation thresholds to improve scores.

For the synthetic driving target, keep the road width, state layout, horizon, agent count, and goal-generation protocol fixed unless a new separately named experiment is added.

## Evaluation Protocol

`scripts/evaluate.sh` must score generated artifacts from `outputs/`; it must not train a model or run the method internally. Report all benefit and constraint metrics listed in `scoring/TARGETS.md` for every scored experiment.

## In-Bounds Changes

Future agents may change guidance objectives, trust-region schedules, optimizer details, re-anchoring hyperparameters, or sampling rules, as long as they preserve the same base generator task and output the same artifact format.

For the driving target, in-bounds work may adjust inference-time guidance terms, trust-region schedules, phased refinement, or the compact diffusion model training budget, while preserving the problem definition and metrics.
