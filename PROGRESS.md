# Progress

## What Works

- Paper analysis is complete for the main method, Appendix B toy experiment, and evaluation tables.
- A small DDPM + OMEGA re-anchoring implementation exists in `method/omega_toy.py`.
- Evaluation code in `eval/evaluate_toy.py` reads method artifacts and writes `scoring/scores.json`.
- Static validation passes with `python validate.py --reference-only`.

## Results

- No compute-job results yet. The first submitted job will run the Appendix B toy reproduction and compare generated artifacts against the toy scoring target.

## Remaining

- Run the toy reproduction in the compute container and inspect `scoring/scores.json`.
- If the toy result supports the Appendix B claim, update milestone to `method_runs` or higher as appropriate.
- Full nuPlan/Waymo reproduction remains dependent on public Nexus model/code availability.

## Issues

- The paper/project assets available in the workspace do not include the Nexus checkpoint or OMEGA source code needed for the full driving benchmark.
- The login environment lacks `numpy` and `torch`, so only syntax checks and validator checks were run locally.

## Deviations from Paper

- Full paper: Nexus pretrained on nuPlan and evaluated on nuPlan/Waymo driving scenes.
- Current reproduction: Appendix B five-mode 2D toy experiment, which the paper uses to isolate OMEGA's KL-constrained re-anchoring behavior. This is a scale/resource substitution caused by unavailable Nexus artifacts, not an algorithm substitution: the implemented computation is DDPM clean-anchor prediction, re-anchored reverse kernels, objective-only guidance, and KL-constrained OMEGA guidance.
