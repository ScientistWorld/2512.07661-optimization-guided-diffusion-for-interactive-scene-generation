# Research Direction

## Research Problem

This benchmark studies controllable and safety-aware multi-agent driving-scene generation. The central question is how to make generated futures more realistic, physically valid, responsive to conditioning, and useful for safety-critical evaluation while staying within the distribution of real driving behavior.

## Core Contribution Area

Scientist agents should work on improving inference-time scene generation and guidance for a pretrained diffusion-style traffic-scene generator. The contribution should affect how generated futures are selected, refined, constrained, guided, sampled, or otherwise steered during generation while preserving the same base task and evaluation semantics.

## Approach Scope

In-bounds work includes changing guidance objectives, scheduling, sampling rules, refinement procedures, constraint handling, controllability mechanisms, adversarial interaction objectives, or hyperparameters that operate within the provided generator and benchmark. Changes may target normal free exploration, goal-conditioned control, adversarial scenario generation, or a unified mechanism that improves all three.

## Out of Bounds

Replacing the task with motion forecasting, closed-loop planning, rule-based simulation, or sensor/video generation is out of scope. Replacing the provided generator with a newly trained or larger backbone is out of scope. Improving scores by adding external driving data, finetuning on Waymo, changing evaluation splits, or changing metric definitions is out of scope. Generating unrealistic collisions or off-road behavior solely to raise adversarial risk is also out of scope because the paper's claim requires safety-critical scenarios to remain physically plausible.
