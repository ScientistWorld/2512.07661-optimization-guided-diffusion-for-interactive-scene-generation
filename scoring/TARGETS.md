# Evaluation Targets

## Primary: free_exploration_nuplan

Unconstrained future generation on nuPlan should produce realistic multi-agent scenes from history and map context.
- **Primary metric**: valid_rate_scene_pct (higher is better)
- **Benefit metrics**: distributional JSD for nearest-agent distance, lateral deviation, angular deviation, and speed (lower is better)
- **Constraint metrics**: collision_rate_scene_pct and offroad_rate_scene_pct (lower is better), kinematic_feasibility_scene_pct (higher is better)
- **How to run**: evaluate generated 8-second futures for the nuPlan validation scenarios under the free-exploration protocol.

## Primary: zero_shot_waymo

The same generator should transfer to Waymo scenes without retraining.
- **Primary metric**: valid_rate_scene_pct (higher is better)
- **Benefit metrics**: distributional JSD for nearest-agent distance, lateral deviation, angular deviation, and speed (lower is better)
- **Constraint metrics**: collision_rate_scene_pct and offroad_rate_scene_pct (lower is better), kinematic_feasibility_scene_pct (higher is better)
- **How to run**: apply the nuPlan-trained setup directly to Waymo Motion scenarios and evaluate with the same free-exploration metrics.

## Primary: goal_conditioned_controllability

Goal-conditioned generation should satisfy user-specified terminal goals while preserving coherent multi-agent traffic.
- **Primary metric**: valid_rate_scene_pct (higher is better)
- **Benefit metrics**: lateral-deviation JSD and speed JSD (lower is better)
- **Constraint metrics**: collision_rate_scene_pct and offroad_rate_scene_pct (lower is better), kinematic_feasibility_scene_pct (higher is better)
- **How to run**: evaluate the 100 nuPlan goal-conditioned test cases with identical goal specifications for every submitted method.

## Primary: adversarial_scene_generation

Safety-critical generation should increase attacker-ego interaction risk without collapsing into implausible or irrelevant failures.
- **Primary metric**: ttc_lt_3s_pct (higher is better)
- **Benefit metrics**: mean_ttc_s (lower is better), ttc_lt_1s_pct and ttc_lt_2s_pct (higher is better), ego_acceleration and ego_jerk (higher indicates stronger ego response)
- **Constraint metrics**: ego_nonresponsible_collision_scene_pct and offroad_rate_scene_pct (lower is better), kinematic_feasibility_scene_pct (higher is better)
- **How to run**: select an attacker from nearby vehicles in the nuPlan free-exploration setting and evaluate adversarial-risk metrics plus physical-plausibility metrics.

## Ablation: guidance_strategy_comparison

The chosen guidance or refinement strategy should improve over alternative guidance baselines under the same free-exploration setting.
- **Primary metric**: valid_rate_scene_pct (higher is better)
- **Benefit metrics**: angular-deviation JSD and speed JSD (lower is better)
- **Constraint metrics**: collision_rate_scene_pct and offroad_rate_scene_permille (lower is better), kinematic_feasibility_scene_pct (higher is better)
- **How to run**: compare methods under the nuPlan free-exploration guidance-comparison protocol.

## Toy: appendix_toy_manifold_guidance

The Appendix B toy target checks whether guidance can move samples toward a low-density preference while preserving a learned multimodal manifold.
- **Primary metric**: guidance_distance (lower is better)
- **Benefit metrics**: guidance_distance
- **Constraint metrics**: nearest_mode_distance, mode_jsd, and off_manifold_rate (lower is better), mode_coverage and mode_entropy (higher is better)
- **How to run**: run `scripts/reproduce.sh`, which evaluates the original and mirrored toy guidance targets.
