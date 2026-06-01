# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

<!-- What is the paper's main contribution? -->

## Approach

<!-- How does the paper solve the problem? Key ideas, architecture, algorithm. -->

## Main Claims

<!-- What are the paper's central claims? Which are primary vs. secondary? -->
# Method Summary

OMEGA is a training-free guidance layer for diffusion-based multi-agent driving-scene generation. At each reverse diffusion step, the base denoiser predicts the clean scene anchor. OMEGA then solves a KL-bounded optimization problem that re-anchors the Gaussian reverse transition toward structurally preferred trajectories while keeping the new transition close to the original model transition.

The paper instantiates the guidance objective with differentiable penalties and constraints for kinematic consistency, map/heading compliance, collision avoidance, state anchoring, and motion smoothness. The KL term is equivalent to a Euclidean trust region around the model-predicted clean sample, with a radius coupled to the reverse-step variance. This lets early denoising steps make larger global corrections and later steps make local corrections near the learned manifold.

The full driving method also uses a two-phase noise schedule. The Warmup phase denoises full trajectories with mostly single-agent structural objectives to establish global motion. The Rolling-Zero phase then refines frames sequentially at low noise and introduces interaction terms against already-refined states.

OMEGA-Adv extends the same re-anchoring framework to attacker-ego scenarios. It alternates ego and attacker best responses and adds a sensitivity term derived from the active collision-avoidance KKT multiplier so the attacker perturbs the ego in a direction that creates plausible, safety-critical interactions.

## Reproduction Scope

The public project page for this paper does not expose the Nexus checkpoint or OMEGA code. This environment therefore implements the paper's Appendix B controlled experiment: a lightweight DDPM trained on a five-mode 2D target distribution, sampled with standard DDPM, objective-only re-anchoring without the KL constraint, and KL-constrained OMEGA re-anchoring. This preserves the paper's core computation for the re-anchored reverse kernel and trust-region guidance, but does not reproduce the full nuPlan/Waymo Nexus experiments.
