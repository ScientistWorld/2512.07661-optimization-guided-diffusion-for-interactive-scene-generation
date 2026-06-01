# Research Direction

## Research Problem

This benchmark studies optimization-guided diffusion sampling in the controlled Appendix B setting from the paper. The goal is to steer samples toward an external preference while preserving the multimodal structure learned by the base diffusion model.

The expanded driving target studies the same optimization-guided diffusion problem for generated multi-agent trajectories: satisfy a requested ego goal while preserving scene validity.

## Core Contribution Area

Scientist agents should work on inference-time diffusion guidance and reverse-step re-anchoring. Improvements should change how the clean anchor is refined, constrained, scheduled, or sampled, while keeping the base five-mode generation problem fixed.

For driving experiments, improvements should remain within inference-time scene-diffusion guidance and constrained trajectory refinement. They should not replace the benchmark with a standalone motion planner or rule-based scene generator.

## In Scope

In-bounds work includes alternative KL/trust-region schedules, constrained optimizers, guidance rewards, adaptive step sizes, and sampling variants that operate on the clean-anchor re-anchoring step.

For driving, in-bounds work also includes alternative validity rewards, interaction penalties, phase schedules, and goal-conditioning refinements that operate through the diffusion sampling process.

## Out of Scope

Replacing the task with a different distribution, training a larger model solely to win the toy metric, changing metric definitions, or hardcoding samples near the guidance point is out of scope. The paper's claim requires guidance gains together with manifold preservation, so methods that collapse off manifold are not valid improvements.

For the driving target, directly optimizing final trajectories outside the diffusion sampler, changing the synthetic road protocol to make validity easier, or writing goal-perfect trajectories into the artifact file without sampling is out of scope.
