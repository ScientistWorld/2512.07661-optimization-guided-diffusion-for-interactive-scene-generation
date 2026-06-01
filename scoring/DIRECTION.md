# Research Direction

## Research Problem

This benchmark studies optimization-guided diffusion sampling in the controlled Appendix B setting from the paper. The goal is to steer samples toward an external preference while preserving the multimodal structure learned by the base diffusion model.

## Core Contribution Area

Scientist agents should work on inference-time diffusion guidance and reverse-step re-anchoring. Improvements should change how the clean anchor is refined, constrained, scheduled, or sampled, while keeping the base five-mode generation problem fixed.

## In Scope

In-bounds work includes alternative KL/trust-region schedules, constrained optimizers, guidance rewards, adaptive step sizes, and sampling variants that operate on the clean-anchor re-anchoring step.

## Out of Scope

Replacing the task with a different distribution, training a larger model solely to win the toy metric, changing metric definitions, or hardcoding samples near the guidance point is out of scope. The paper's claim requires guidance gains together with manifold preservation, so methods that collapse off manifold are not valid improvements.
