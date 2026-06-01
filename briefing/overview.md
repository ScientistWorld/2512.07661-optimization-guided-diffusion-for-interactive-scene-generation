# Overview

- **Paper ID:** <!-- e.g. 1706.03762 -->
- **Title:** <!-- e.g. Attention Is All You Need -->
- **Domain:** <!-- e.g. Computer Vision / Object Detection -->
- **TL;DR:** <!-- One sentence: what this paper does and why it matters -->

## Short Summary

<!-- 3-5 sentences covering the problem, approach, and main findings -->

## Key Results

<!-- 2-3 bullet points: main findings or numbers in bullet points -->
# Overview

The paper introduces OMEGA, a training-free optimization-guided sampler for diffusion-based interactive driving-scene generation. Instead of retraining the scene generator, OMEGA refines the clean-sample anchor at each reverse diffusion step with a KL-bounded trust region, improving physical validity, controllability, and adversarial scenario generation while staying close to the base model distribution.

The paper reports large gains for a Nexus backbone on nuPlan and Waymo, including higher scene valid rates, better goal-conditioned generation, and more short-TTC adversarial interactions with maintained plausibility. This workspace currently reproduces the Appendix B toy experiment that isolates the central re-anchoring mechanism on a five-mode 2D diffusion model.
