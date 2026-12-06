# Overview

- **Paper ID:** 2512.07661
- **Title:** Optimization-Guided Diffusion for Interactive Scene Generation (OMEGA)
- **Domain:** Autonomous driving / diffusion-based scene generation / training-free guidance
- **TL;DR:** Re-anchor every reverse diffusion step of a frozen scene generator
  by a KL-bounded constrained optimisation so that generated driving scenes
  satisfy structural, behavioural and user constraints without leaving the
  learned data manifold.

## Short Summary

Diffusion scene generators produce realistic multi-agent futures but often
violate physical constraints and cannot be steered to rare, user-specified
behaviour.  OMEGA treats each reverse step as a Gaussian kernel anchored on
the model's clean-sample estimate and moves that anchor to maximise a
structured objective inside a KL trust region whose radius scales with the
step's noise level.  On nuPlan and Waymo with the Nexus backbone it raises
the scene valid rate (32% to 72% free exploration, 11% to 80% goal-conditioned)
and, with a game-theoretic extension, produces more safety-critical
interactions.  A 2-D toy (Appendix B) shows that unconstrained objective
guidance leaves the data manifold while the KL-bounded version moves samples
toward a low-density target and stays on it.

## Key Results

- Goal-conditioned controllability on nuPlan: valid rate 11% (Nexus) to 80% (Nexus-Omega).
- Removing the KL constraint collapses realism (Table 3 ablation; Appendix B toy).
- This gym reproduces the claim on a scaled single-vehicle benchmark with a
  frozen DDPM backbone, hidden test world and exact ground-truth conditional
  futures (see `scoring/EXPERIMENTS.md`).
