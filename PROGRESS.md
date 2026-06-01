# Progress

## What Works

- Paper analysis is complete for the main method, Appendix B toy experiment, and evaluation tables.
- A small DDPM + OMEGA re-anchoring implementation exists in `method/omega_toy.py`.
- Evaluation code in `eval/evaluate_toy.py` reads method artifacts and writes `scoring/scores.json`.
- Static validation passes with `python validate.py --reference-only`.
- Compute job `174c7329-adc` ran the reproduction end-to-end and `python validate.py --compare` passed.

## Results

- Job `174c7329-adc` results on the Appendix B toy experiment:
  - Unguided DDPM: guidance distance 3.391, nearest-mode distance 0.214, mode coverage 1.000, mode entropy 0.988, off-manifold rate 0.0068.
  - Objective-only guidance: guidance distance 0.031, nearest-mode distance 1.676, mode coverage 0.200, mode entropy 0.000, off-manifold rate 1.000.
  - OMEGA: guidance distance 2.443, nearest-mode distance 0.252, mode coverage 0.600, mode entropy 0.780, off-manifold rate 0.0078.
  - Interpretation: OMEGA moves samples toward the guidance point while preserving the learned manifold far better than unconstrained objective guidance.

## Remaining

- Run a larger toy reproduction with more DDPM training steps and samples to reduce sampling noise and strengthen the claim.
- Decide whether the Appendix B mechanism reproduction is sufficient for `core_claim`; full driving-scene results remain blocked by missing Nexus artifacts.
- Full nuPlan/Waymo reproduction remains dependent on public Nexus model/code availability.

## Issues

- The paper/project assets available in the workspace do not include the Nexus checkpoint or OMEGA source code needed for the full driving benchmark.
- The login environment lacks `numpy` and `torch`, so only syntax checks and validator checks were run locally.

## Deviations from Paper

- Full paper: Nexus pretrained on nuPlan and evaluated on nuPlan/Waymo driving scenes.
- Current reproduction: Appendix B five-mode 2D toy experiment, which the paper uses to isolate OMEGA's KL-constrained re-anchoring behavior. This is a scale/resource substitution caused by unavailable Nexus artifacts, not an algorithm substitution: the implemented computation is DDPM clean-anchor prediction, re-anchored reverse kernels, objective-only guidance, and KL-constrained OMEGA guidance.
