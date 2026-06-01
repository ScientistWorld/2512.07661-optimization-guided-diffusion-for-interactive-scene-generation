# Evaluation

## Metrics

Distributional realism is measured with Jensen-Shannon divergence (JSD) between generated trajectories and real driving logs. The reported statistics are nearest-agent distance, lateral deviation to lane centerlines, angular deviation from lane heading, and speed. Lower JSD is better.

Physical and behavioral plausibility is measured by collision rate, off-road rate, kinematic feasibility, and scene valid rate. Collision and off-road rates are reported at per-agent and per-scene levels where available, with lower values better. Kinematic feasibility and valid rate are reported as rates, with higher values better. A scene is valid only when all agents avoid collisions, remain on-road, and satisfy kinematic limits.

For adversarial scene generation, risk is measured by mean ego time-to-collision (TTC), the percentage of scenes or frames with TTC below 1, 2, and 3 seconds, ego acceleration, ego jerk, ego non-responsible collision rate, off-road rate, and kinematic feasibility. Higher short-TTC rates and stronger ego responses indicate more challenging scenarios, but they must be interpreted together with low non-responsible collision/off-road rates and high kinematic feasibility.

## Baselines and Targets

Reference levels should include real driving logs as an oracle where reported, unguided or base diffusion-scene generation baselines, prior guidance baselines, and the paper's reported best results. The primary free-exploration targets are the paper-reported scene valid rates of 72.27% on nuPlan and 81.95% in zero-shot Waymo evaluation, while maintaining improved distributional JSD, collision, off-road, and kinematic-feasibility metrics.

For goal-conditioned generation, the main target is 80.00% scene valid rate on the paper's 100 goal-conditioned nuPlan test cases, together with low lane/speed divergence, low collision and off-road rates, and high kinematic feasibility.

For adversarial generation, the target is not simply to maximize crashes. A strong result increases short-TTC exposure, especially TTC below 2 and 3 seconds, while keeping off-road and kinematic-feasibility metrics competitive with safer baselines and avoiding irrelevant ego non-responsible collisions.

## Evaluation Protocol

Free exploration uses observed history and local map context to generate an 8-second multi-agent future at 0.5-second intervals. The paper evaluates 4,096 nuPlan validation scenarios with four stochastic samples each, producing 16,384 generated futures. Zero-shot generalization uses the same inference and evaluation protocol on 4,096 Waymo Motion scenarios with four samples each and no retraining or fine-tuning on Waymo.

Goal-conditioned controllability uses 25 nuPlan validation scenarios. One or two vehicles, including the ego in some cases, receive terminal goal conditions. Four goal sets are evaluated per scenario, giving 100 test cases. Metrics are computed on the completed multi-agent scene, not only on the controlled agents.

Adversarial generation uses the free-exploration setting with one attacker vehicle sampled from nearby vehicles for each nuPlan scene. Evaluation combines adversarial-risk metrics with the same physical-plausibility checks used in normal generation.
