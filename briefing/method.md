# Method Summary (paper: OMEGA, arXiv 2512.07661)

OMEGA is a training-free guidance layer for a frozen diffusion-based scene
generator.  At each reverse step the backbone's noise prediction gives a
clean-sample estimate x~0 (Eq. 4), and the DDPM reverse kernel is a Gaussian
anchored on it, N(A_t x~0 + C_t x_t, sigma_t^2 I) (Eqs. 5-6).  OMEGA
re-anchors the kernel: it solves

    x^0 = argmax_x  lambda_t R(x) - KL(P_t(x) || Q_t(x~0))   s.t.  KL <= kappa_t

(Eq. 8), where the KL between the two equal-covariance Gaussians is
A_t^2 / (2 sigma_t^2) ||x - x~0||^2, i.e. a quadratic stabiliser plus a
Euclidean trust region of radius sqrt(2 kappa_t) sigma_t / |A_t| (Eq. A9),
and samples x_{t-1} from the re-anchored kernel.  Early, noisy steps allow
large anchor moves whose effect on x_{t-1} is small; late steps confine the
correction to a narrow ball around the model's prediction.  R(x) is a
structured objective with penalties for kinematic consistency, rule
compliance, collision avoidance, state (goal) consistency and smoothness.
The paper also uses a two-phase Warmup / Rolling-Zero noise schedule and a
game-theoretic attacker extension (OMEGA-Adv).

## What this workspace implements

`method/omega/sampler.py` implements the re-anchoring on the trajectory
benchmark, in the backbone's normalised diffusion space where the reverse
kernels live.  R = goal state-consistency penalty (quadratic, Eq. A7) +
obstacle clearance penalty ([g]_+^2 on points along the path, the
safety-circle constraint of App. C.2) + acceleration/jerk smoothness
including the junction with the observed history.  The anchor problem is
solved exactly rather than by a few gradient steps: the goal and smoothness
terms are quadratic, so each step is a trust-region subproblem (eigen-
decomposition + bisection on the ball multiplier); the obstacle term is
handled by a fixed number of Gauss-Newton iterations of that subproblem.
Every future is its own reverse chain driven only by its own generator, as
in the paper, where each scene is sampled independently.  kappa and lambda
are held constant over steps (the paper indexes them by t but gives no
schedule; the trust radius still scales with sigma_t/A_t) and are selected
on the train split by `method/omega/tune.py` (kappa = 10, lambda = 10).  At
that setting the ball constraint rarely binds: the quadratic KL stabiliser of
Eq. 8 does most of the regularising (kappa x3 or /3 changes nothing measurable,
kappa /100 and removing the KL term both fall far below).

Departures from the paper: one vehicle instead of multi-agent scenes, a small
residual-MLP DDPM trained on a procedural world instead of Nexus on nuPlan,
no Rolling-Zero phase (the backbone is trained with one noise level for the
whole future, so every step is a full-horizon Warmup-style step), and no
OMEGA-Adv experiment.  The Appendix B comparison (unguided sampling vs.
objective-only re-anchoring vs. KL-bounded re-anchoring) is reproduced by the
evaluator's two baselines against OMEGA.
