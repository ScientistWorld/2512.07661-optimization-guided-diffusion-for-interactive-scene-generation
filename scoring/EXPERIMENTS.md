# Experiment Overview

# Experiments

## appendix_toy_manifold_guidance

This experiment checks the paper's controlled toy claim from Appendix B: external guidance should move samples toward a desired low-density direction, but the full constrained method should preserve the learned five-mode distribution better than objective-only guidance. The evaluator compares unguided sampling, objective-only guidance, and the constrained guided variant using generated sample artifacts.

The key benefit metric is distance to the guidance point. The key constraint metrics are nearest-mode distance, mode coverage, mode entropy, mode JSD, and off-manifold rate. A useful result should improve guidance over unguided sampling while avoiding the severe off-manifold drift expected from unconstrained guidance.

## appendix_toy_manifold_guidance_left

This repeats the same Appendix B-style check with the guidance point mirrored to a different low-density region. It is intended to verify that the constrained guided variant's behavior is not tied to a single target location.

## Full Driving Tables

The paper's primary reported experiments are captured in `scoring/reference.json`: nuPlan free exploration, zero-shot Waymo free exploration, goal-conditioned controllability, adversarial generation, and guidance strategy comparison. They are documented as future expansion targets because the public Nexus checkpoint and code were not available from the paper assets during this reproduction turn.
