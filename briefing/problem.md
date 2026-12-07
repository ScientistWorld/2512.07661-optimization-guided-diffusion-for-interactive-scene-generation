# Problem Definition

## Setting

A diffusion model of vehicle motion has already been trained and is frozen.
Given the last 2 s of a vehicle's track (5 positions at 0.5 s spacing, the
current position at the origin, heading +x), it generates the next 8 s as 16
future positions.  It plays the role of a pretrained driving-scene generator:
it knows what realistic motion looks like, but it knows nothing about the task
a user wants to impose at generation time.

A task asks for futures that satisfy user constraints:

- **Goal reaching in a low-density region** (`goal_reaching_low_density`):
  the final position must lie within 2 m of a requested goal point.  Goals are
  chosen where real futures of that history rarely end (0.1-0.4% of them
  reach the goal), so plain sampling of the model almost never satisfies them.
- **Goal with an obstacle** (`goal_conditioned_obstacle`): the same, and the
  path must also stay clear of a circular obstacle placed on typical
  goal-reaching paths (again 0.1-0.4% of real futures satisfy both).

For each task a method returns 64 futures.

## What a good answer is

The ideal output is a set of independent exact samples from the *real*
distribution of futures given the observed history, conditioned on the task
constraints: futures that satisfy the constraints and still look like real
driving (realistic speed, acceleration and heading profiles, continuous with
the observed history, diverse in the way real futures are).  Satisfying the
constraints by distorting trajectories, collapsing all samples onto one path,
or ignoring the constraints all score poorly.

## Rules of the game

- The backbone may only be queried through the `denoiser` the evaluator
  passes to the method; it may not be retrained or replaced.  Each requested
  future has a budget of 100 backbone evaluations (one full 100-step reverse
  chain); exceeding the budget fails the run.
- The 64 futures of a task must be independent samples: future `i` may
  depend only on the task, the method's config and the `i`-th random
  generator the evaluator hands over.  Selecting, copying, re-weighting or
  resampling futures across the batch is outside the contract, and the
  evaluator checks it (see `evaluation.md`).
- The visible train split (`data/`) has its own world simulator, backbone and
  tasks for development.  The hidden test uses a different world with a
  different repertoire of manoeuvres, a backbone trained on that world, and
  tasks the method has never seen.  A method therefore has to work from the
  backbone it is handed, not from knowledge of the train world.
- Methods are training-free with respect to the backbone: any procedure that
  turns backbone queries into constrained samples is in scope.
