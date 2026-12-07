# Experiments

Both experiments ask a sampler built on a frozen trajectory diffusion model
to produce futures of a vehicle that satisfy a constraint the model was never
trained on, and score the result against exact samples of the real
conditional distribution.  They are scored on a hidden test world, backbone
and task set that differ from the visible train split, so a method must work
from the model it is handed.

## goal_reaching_low_density (weight 0.4)

Establishes whether a method can make a pretrained generator satisfy a
user-specified goal that lies in a low-probability region of its learned
distribution (real futures of the same history reach it only 0.1-0.4% of the
time), without paying for it in realism.  The benefit is the fraction of
returned futures that are valid (reach the goal and are still realistic,
feasible and on the data manifold); the constraints are diversity (coverage
of the real conditional futures), the distance between the returned futures'
distribution and the exact conditional one, and distributional realism of
speed, acceleration and yaw rate.  It mirrors the paper's toy study of
guidance toward a low-density point and its goal-conditioned controllability
results.

## goal_conditioned_obstacle (weight 0.6)

The same question with a safety constraint added: futures must also avoid an
obstacle placed on typical goal-reaching paths.  It mirrors the paper's
claim that the generated scenes become valid more often (goal reached,
no collision, kinematically feasible) while their realism is preserved.  Same
benefit and constraint metrics as above; weighted higher because it combines
controllability with collision avoidance, as the paper's main validity
results do.

## What is held fixed

Both experiments use 40 tasks, 64 independent futures per task, 100 backbone
evaluations per future, the same per-future seeds for every method, and
ground truth drawn by the evaluator after the method has returned.
