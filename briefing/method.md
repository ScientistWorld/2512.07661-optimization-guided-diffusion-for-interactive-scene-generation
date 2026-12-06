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

`method/omega/sampler.py` implements the re-anchoring exactly as above on the
trajectory benchmark: the anchor problem is solved in the backbone's
normalised diffusion space by monotone projected gradient ascent (8
iterations), with R = goal state-consistency penalty + obstacle clearance
penalty ([g]_+^2 on points along the path) + acceleration/jerk smoothness
including the junction with the observed history.  kappa and lambda are held
constant over steps (the trust radius still scales with sigma_t/A_t) and are
selected on the train split by `method/omega/tune.py`.

Departures from the paper: one vehicle instead of multi-agent scenes, a small
residual-MLP DDPM trained on a procedural world instead of Nexus on nuPlan,
no Rolling-Zero phase (the backbone is trained with one noise level for the
whole future, so every step is a full-horizon Warmup-style step), and no
OMEGA-Adv experiment.  The Appendix B comparison (unguided sampling vs.
objective-only re-anchoring vs. KL-bounded re-anchoring) is reproduced by the
evaluator's two baselines against OMEGA.
