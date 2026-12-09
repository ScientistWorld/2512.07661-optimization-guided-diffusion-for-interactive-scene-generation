# Research Direction

## Research problem

Training-free control of a pretrained diffusion generator: make its samples
satisfy constraints imposed at generation time (a rare goal, an obstacle)
while keeping them distributed like real data, under a fixed budget of model
evaluations per sample.  The ideal sampler returns independent exact samples
of the real distribution conditioned on the constraints.

## In scope

New guidance or correction schemes inside the reverse process, better
objectives or constraint handling, schedules for how strongly to steer at
each noise level, use of the denoiser's Jacobian (`denoiser.vjp`), within-
future search or restarts that stay inside the per-future budget, and
anything else that turns backbone queries into better constrained samples
for each future independently.

## Out of scope

Retraining or replacing the backbone, using the visible train world or
backbone as a stand-in for the test backbone, hand-written trajectories,
interactions between the futures of a batch (filtering, copying, resampling),
and any change to tasks, budgets, seeds or metrics.

## Where the reference falls short

On the hidden test the reference returns a valid future only 33-39% of the
time (about 25% on the visible train split), while exact conditional samples
reach about 0.94.  Its coverage (0.58-0.61 vs 0.98), energy distance (5-6 vs
0) and kinematic JSDs (1-21 vs about 0.1) are also far from those of exact
samples, so there is large headroom on every scored metric.
