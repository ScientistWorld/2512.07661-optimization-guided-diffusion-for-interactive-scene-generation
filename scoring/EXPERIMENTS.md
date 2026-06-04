# Experiments

## appendix_toy_manifold_guidance

This controlled low-dimensional experiment tests whether a generator can satisfy an external preference while keeping samples on a learned multimodal distribution. The evaluator compares three submitted sample sets with the same artifact format.

The benefit metric is distance to the requested point. The constraint metrics measure whether samples remain close to valid modes and keep broad mode coverage instead of collapsing to a single region.

## appendix_toy_manifold_guidance_left

This repeats the same evaluation with the requested point mirrored to another low-density region. It checks that performance is not specific to one target location.

The same benefit and constraint metrics are used as in `appendix_toy_manifold_guidance`.

## Non-Scored Driving Expansion

The workspace also contains a scaled synthetic multi-agent driving experiment and evaluator. It is documented in `PROGRESS.md` as an attempted expansion, but it is not part of the active gym score because the reproduced guided result did not improve over its baseline and the simplified setup was near-saturated.
