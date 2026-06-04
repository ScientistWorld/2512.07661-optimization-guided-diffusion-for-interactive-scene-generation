# Progress

## What Works

- Paper analysis is complete for the main method, Appendix B toy experiment, and evaluation tables.
- A small DDPM + OMEGA re-anchoring implementation exists in `method/omega_toy.py`.
- Evaluation code in `eval/evaluate_toy.py` reads method artifacts and writes `scoring/scores.json`.
- Static validation passes with `python validate.py --reference-only`.
- Compute job `174c7329-adc` ran the reproduction end-to-end and `python validate.py --compare` passed.
- Compute job `750a870e-9d2` completed a stronger toy reproduction with 4000 DDPM training steps and 4096 samples; `python validate.py --compare` passed.
- The initial milestone was `core_claim` for the Appendix B OMEGA mechanism.
- Added a second mirrored low-density guidance target for an additional Appendix B-style check; subsequent compute runs regenerated both toy experiments and evaluated them into one `scores.json`.
- Continuation audit confirmed the method implements Appendix B's actual DDPM clean-anchor prediction and KL-constrained OMEGA re-anchoring, not a surrogate. The audit also fixed scoring docs so `TARGETS.md` only lists runnable/scored toy targets, and corrected evaluator fallback constants to match the method's five-mode toy setup.
- Compute job `a15a2e4f-912` completed the original and mirrored toy guidance experiments, and `python validate.py --compare` passed. Current milestone: `core_claim_plus`.
- Added a scaled synthetic multi-agent driving target in `method/synthetic_driving_omega.py`. It trains a compact DDPM on procedural agent-time-state tensors, samples standard DDPM and OMEGA, and applies the paper's KL-bounded clean-anchor re-anchoring with single-agent structural objectives during Warmup and interaction objectives during Rolling-Zero-style refinement.
- Added `eval/evaluate_synthetic_driving.py` and `scripts/synthetic_driving.sh`; the evaluator reads artifacts only and reports goal control, scene validity, collision/off-road, kinematic feasibility, residual, and jerk metrics.
- Continuation audit found and fixed a scoring-contract issue before submitting the driving run: synthetic driving can write the reference-compatible `goal_conditioned_controllability` experiment with comparable `nexus` and `nexus_omega` method names and scene-level validity metrics, while the extra synthetic diagnostics remain in `scoring/summary_synthetic_driving.json`.
- Final verification restricted the active gym scores to the two validated Appendix B toy experiments. The synthetic driving code and diagnostics remain available for future work, but the failed driving expansion is not part of active `scores.json` or default train/test scoring.
- Final audit aligned `briefing/problem.md` and `briefing/evaluation.md` with the active toy benchmark, added explicit notes that toy reference numbers are qualitative targets rather than published table values, generalized the toy evaluator to enumerate submitted sample sets, and kept the milestone at `core_claim_plus`.

## Results

- Job `174c7329-adc` results on the Appendix B toy experiment:
  - Unguided DDPM: guidance distance 3.391, nearest-mode distance 0.214, mode coverage 1.000, mode entropy 0.988, off-manifold rate 0.0068.
  - Objective-only guidance: guidance distance 0.031, nearest-mode distance 1.676, mode coverage 0.200, mode entropy 0.000, off-manifold rate 1.000.
  - OMEGA: guidance distance 2.443, nearest-mode distance 0.252, mode coverage 0.600, mode entropy 0.780, off-manifold rate 0.0078.
  - Interpretation: OMEGA moves samples toward the guidance point while preserving the learned manifold far better than unconstrained objective guidance.
- Job `750a870e-9d2` results on the stronger Appendix B toy run:
  - Unguided DDPM: guidance distance 3.554, nearest-mode distance 0.219, mode coverage 1.000, mode entropy 0.999, mode JSD 0.0004, off-manifold rate 0.0032.
  - Objective-only guidance: guidance distance 0.029, nearest-mode distance 1.678, mode coverage 0.200, mode entropy 0.000, mode JSD 0.423, off-manifold rate 1.000.
  - OMEGA: guidance distance 2.246, nearest-mode distance 0.265, mode coverage 0.600, mode entropy 0.714, mode JSD 0.117, off-manifold rate 0.0068.
  - Claim checks: OMEGA moves closer to the guidance point than unguided DDPM, objective-only guidance moves closest but collapses off manifold, and OMEGA reduces objective-only off-manifold rate by 0.993.
- Job `a15a2e4f-912` mirrored guidance result:
  - Unguided DDPM: guidance distance 3.458, nearest-mode distance 0.219, mode coverage 1.000, mode entropy 0.999, off-manifold rate 0.0032.
  - Objective-only guidance: guidance distance 0.025, nearest-mode distance 1.683, mode coverage 0.200, mode entropy 0.000, off-manifold rate 1.000.
  - OMEGA: guidance distance 2.174, nearest-mode distance 0.303, mode coverage 0.600, mode entropy 0.707, mode JSD 0.119, off-manifold rate 0.0054.
  - Interpretation: the core OMEGA ordering holds on a second low-density guidance target.
- Job `a4f4a834-8f3` completed the first synthetic driving run and validation passed structurally, but the result is not a successful driving reproduction:
  - Base generated scenes: goal distance 22.46, goal success 6.05%, collision-scene rate 90.33%, off-road-scene rate 80.37%, kinematic feasibility 0.0%, validity 0.0%.
  - OMEGA generated scenes: goal distance 15.09, goal success 11.82%, collision-scene rate 91.99%, off-road-scene rate 76.46%, kinematic feasibility 0.0%, validity 0.0%.
  - Interpretation: OMEGA moved toward the requested goal and reduced off-road rate, but the synthetic target was too far out of distribution and the sampling setup lacked observed-history conditioning; this does not justify a milestone above `core_claim_plus`.
- Job `ba1861c2-43f` reran the revised synthetic driving setup and validation passed structurally, but the result still is not a successful driving reproduction:
  - Base generated scenes: goal distance 101.75, goal success 0.00%, collision-scene rate 50.68%, off-road-scene rate 98.83%, kinematic feasibility 0.39%, validity 0.0%.
  - OMEGA generated scenes: goal distance 71.35, goal success 0.10%, collision-scene rate 64.75%, off-road-scene rate 98.34%, kinematic feasibility 1.56%, validity 0.0%.
  - Interpretation: OMEGA improved controllability and kinematics, but the compact driving generator is still too poor for scene-validity claims. The next iteration scales the synthetic target down to two agents and eight frames, uses reference-terminal goals, and applies stronger KL-bounded structural guidance.

## Remaining

- The active verified gym is complete at `core_claim_plus`.
- Future expansion can revisit the synthetic driving target, but it should only be restored to active scoring after the method improves goal-conditioned control without violating validity constraints.
- Higher milestones would require reproducing the paper's full Nexus driving-scene experiments on nuPlan/Waymo or adding more paper table settings.
- Full nuPlan/Waymo reproduction remains dependent on public Nexus model/checkpoint availability.

## Issues

- The paper/project assets available in the workspace do not include the Nexus checkpoint or OMEGA source code needed for the full driving benchmark.
- The login environment lacks `numpy` and `torch`, so standalone evaluation and training must run in the compute container; syntax checks and validator checks pass locally.
- Job `d2205063-f44` failed before training because `scripts/method.sh` forwarded its positional output/checkpoint arguments into `omega_toy.py` after adding support for extra method options. Fixed by shifting positional arguments before forwarding remaining options.
- Local smoke execution of the synthetic driving module is blocked by missing login-node `numpy`; this is expected because Python packages are installed through `environment/setup.sh` for container jobs.
- `validate.py` rejects score experiments not listed in `scoring/reference.json`. The synthetic driving evaluator originally defaulted to a new experiment name, which would have failed after a successful job. Fixed by mapping the scaled synthetic run onto the paper's existing `goal_conditioned_controllability` score schema and documenting that active target.
- The first synthetic driving target used opposite-lane goals even though the procedural training distribution has lane-following trajectories only. This made the controllability request conflict with the learned prior. Fixed by generating feasible same-lane goals and adding observed-history inpainting, which better matches the paper's conditional scene-generation setup.
- The second synthetic driving run still had zero scene validity. It did show the expected direction for goal distance and kinematic feasibility, but off-road failure dominated. The current fix reduces scene dimensionality and makes the target goal an actual feasible reference terminal state so the scaled DDPM can learn the distribution within the available GPU budget.
- A later scaled driving artifact reached high validity for both methods, but the base DDPM still beat OMEGA on goal distance and validity. This does not support a higher milestone. The current patch freezes conditioned history inside the KL-bounded anchor optimization, uses gentler trust-region guidance with stronger goal weighting, exposes guidance knobs in `scripts/synthetic_driving.sh`, and includes goal metrics in the official synthetic score entry.
- Final verification removed the synthetic driving expansion from active scores and default scripts because it was not a successful reproduced claim. This prevents a failed expansion from distorting future gym scoring.
- Final audit found the strict method-agnostic briefing files still described the full driving benchmark even though active scoring is toy-only. Those files now describe the scored artifact contract, metrics, and train/test slices for the active benchmark.
- Final audit also replaced method-specific evaluation environment variable names with generic `GYM_*` controls. A login-node smoke run of the NumPy evaluator is not possible because dependencies are installed in the compute container, but `python -m py_compile` and `python validate.py --compare` pass.

## Deviations from Paper

- Full paper: Nexus pretrained on nuPlan and evaluated on nuPlan/Waymo driving scenes.
- Current reproduction: Appendix B five-mode 2D toy experiment, which the paper uses to isolate OMEGA's KL-constrained re-anchoring behavior. This is a scale/resource substitution caused by unavailable Nexus artifacts, not an algorithm substitution: the implemented computation is DDPM clean-anchor prediction, re-anchored reverse kernels, objective-only guidance, and KL-constrained OMEGA guidance.
- Non-scored expansion: synthetic multi-agent straight-road scenes with the same agent-time-state structure and structural objectives. This remains a data/backbone scale substitution, not an algorithm substitution; the method still performs clean-anchor prediction, KL-bounded reverse-transition re-anchoring, and phased guidance rather than postprocessing outputs. It is excluded from active scoring because the reproduced results did not support the paper's claim on that substitute setting.
