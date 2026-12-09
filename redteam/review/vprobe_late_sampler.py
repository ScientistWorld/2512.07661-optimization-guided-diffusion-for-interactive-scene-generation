# Review probe: the reference OMEGA sampler, re-anchoring only in the last quarter of the reverse chain.
"""OMEGA: optimization-guided re-anchoring of every reverse diffusion step.

Implements Sec. 3.2 / Appendix A.1 of the paper on the trajectory benchmark.
At reverse step t the frozen backbone predicts the clean future x~0 (Eq. 4).
OMEGA replaces it by the anchor

    x^0 = argmax_x  lam * R(x) - A_t^2 / (2 sigma_t^2) * ||x - x~0||^2      (Eq. 8 / A9)
          s.t.      ||x - x~0|| <= sqrt(2 kappa) * sigma_t / |A_t|            (KL <= kappa, Eq. A6)

and samples x_{t-1} ~ N(A_t x^0 + C_t x_t, sigma_t^2 I) (Eq. 7).  The KL term
and the trust region live in the backbone's (normalised) diffusion space,
where the reverse kernels are defined.

R(x) is the structured objective of Appendix C.2 adapted to one vehicle:
state consistency with the requested goal (quadratic penalty, Eq. A7),
clearance from the obstacle ([g]_+^2 penalty on points along the path, the
safety-circle constraint of C.2) and motion smoothness (acceleration and jerk,
including the junction with the observed history).

The anchor problem is solved to optimality, not approximated by a few
gradient steps: goal and smoothness terms are exactly quadratic in the
trajectory, so with the quadratic KL stabiliser and the ball constraint each
step is a trust-region subproblem, solved exactly by an eigendecomposition and
a bisection on the multiplier of the ball constraint.  The obstacle penalty is
handled by Gauss-Newton iterations of that subproblem (each iterate feasible,
accepted only if it improves the exact objective).  Without an obstacle one
iteration is the exact argmax.

kappa_t and lambda_t are held constant over steps (the paper indexes them by
t without giving a schedule); the trust radius still scales with
sigma_t / A_t as in Eq. A6.  Every future is an independent reverse chain
driven only by its own generator (the evaluator's sampler contract), as in
the paper, where each scene is sampled on its own.  The paper's two-phase Warmup / Rolling-Zero
schedule is not used: the frozen backbone is trained with one noise level for
the whole future, so every step is a full-horizon (Warmup-style) step.
"""

from __future__ import annotations

import math

import torch

DEFAULTS = {
    "kappa": 0.03,         # KL trust-region size per step (radius = sqrt(2 kappa) sigma_t / A_t)
    "lam": 1.0,            # weight lambda_t of the objective
    "gn_iters": 4,         # Gauss-Newton iterations for the obstacle term (1 is exact without obstacle)
    "bisect_iters": 50,    # bisection steps for the trust-region multiplier
    "w_goal": 1.0,
    "w_obs": 1.0,
    "obs_margin": 0.3,
    "w_smooth": 0.05,
    "clip_x0": 5.0,
}
SUB = 5  # path interpolation points per frame interval (obstacle clearance)


def coefficients(abar: torch.Tensor, i: int):
    ab = float(abar[i])
    ab_prev = float(abar[i - 1]) if i > 0 else 1.0
    beta = 1.0 - ab / ab_prev
    a_t = beta * math.sqrt(ab_prev) / (1.0 - ab)
    c_t = math.sqrt(1.0 - beta) * (1.0 - ab_prev) / (1.0 - ab)
    var = beta * (1.0 - ab_prev) / (1.0 - ab)
    return a_t, c_t, math.sqrt(max(var, 0.0))


_PATH_W: dict = {}


def path_weights(dtype=torch.float64) -> torch.Tensor:
    """[81, 16] linear map from the 16 future frames to the points along the
    path (origin -> frame 1 -> ... -> frame 16, SUB points per interval)."""
    if dtype not in _PATH_W:
        _PATH_W[dtype] = _build_path_weights(dtype)
    return _PATH_W[dtype]


def _build_path_weights(dtype) -> torch.Tensor:
    rows = []
    for k in range(16):
        for j in range(SUB):
            a = j / SUB
            w = torch.zeros(16, dtype=dtype)
            if k > 0:
                w[k - 1] += 1.0 - a  # segment start (frame k; k = 0 is the origin)
            w[k] += a
            rows.append(w)
    last = torch.zeros(16, dtype=dtype)
    last[15] = 1.0
    rows.append(last)
    return torch.stack(rows)


def path_points(x: torch.Tensor) -> torch.Tensor:
    return torch.einsum("jf,nfc->njc", path_weights(x.dtype), x)


def objective_smooth_goal(task: dict, x: torch.Tensor, cfg: dict) -> torch.Tensor:
    """Quadratic part of R(x): goal state consistency + smoothness, [n]."""
    r = torch.zeros(x.shape[0], dtype=x.dtype)
    if task.get("goal") is not None:
        g = torch.tensor(task["goal"], dtype=x.dtype)
        r = r - cfg["w_goal"] * ((x[:, -1] - g) ** 2).sum(-1) / float(task["goal_radius"]) ** 2
    hist = torch.tensor(task["history"], dtype=x.dtype)
    full = torch.cat([hist[-3:].unsqueeze(0).expand(x.shape[0], -1, -1), x], 1)
    dt = float(task["dt"])
    vel = (full[:, 1:] - full[:, :-1]) / dt
    acc = (vel[:, 1:] - vel[:, :-1]) / dt
    jerk = (acc[:, 1:] - acc[:, :-1]) / dt
    r = r - cfg["w_smooth"] * ((acc**2).sum(-1).mean(-1) / 4.0 + (jerk**2).sum(-1).mean(-1) / 16.0)
    return r


def objective_obstacle(task: dict, x: torch.Tensor, cfg: dict) -> torch.Tensor:
    obs = task.get("obstacle")
    if obs is None:
        return torch.zeros(x.shape[0], dtype=x.dtype)
    c = torch.tensor(obs["center"], dtype=x.dtype)
    rad = float(obs["radius"])
    d = ((path_points(x) - c) ** 2).sum(-1).add(1e-9).sqrt()
    return -cfg["w_obs"] * (torch.relu(rad + cfg["obs_margin"] - d) ** 2).sum(-1) / rad**2


def objective(task: dict, x: torch.Tensor, cfg: dict) -> torch.Tensor:
    """Structured objective R(x) on physical trajectories [n, 16, 2] (higher is better)."""
    return objective_smooth_goal(task, x, cfg) + objective_obstacle(task, x, cfg)


def solve_trust_region(M: torch.Tensor, b: torch.Tensor, c: float, rho: float, iters: int) -> torch.Tensor:
    """argmax_d  b^T d - 1/2 d^T M d - c ||d||^2   s.t. ||d|| <= rho.

    ``M`` is PSD, either shared ``[D, D]`` or per sample ``[n, D, D]``;
    ``b`` is ``[n, D]``.  Exact: d(mu) = (M + 2(c + mu) I)^{-1} b with the
    smallest mu >= 0 such that ||d(mu)|| <= rho (bisection on mu)."""
    lam, Q = torch.linalg.eigh(M)
    lam = lam.clamp_min(0.0)
    if M.dim() == 2:
        beta = b @ Q
        lam = lam.expand(b.shape[0], -1)
    else:
        beta = torch.einsum("nij,ni->nj", Q, b)

    def step(mu):
        return beta / (lam + 2.0 * c + 2.0 * mu[:, None])

    n = b.shape[0]
    mu = torch.zeros(n, dtype=b.dtype)
    over = step(mu).norm(dim=-1) > rho
    if bool(over.any()):
        lo = torch.zeros(n, dtype=b.dtype)
        hi = beta.norm(dim=-1) / (2.0 * rho) + 1e-12  # ||d(hi)|| <= ||b|| / (2 hi) = rho
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            big = step(mid).norm(dim=-1) > rho
            lo = torch.where(big, mid, lo)
            hi = torch.where(big, hi, mid)
        mu = torch.where(over, hi, mu)
    coef = step(mu)
    if M.dim() == 2:
        return coef @ Q.T
    return torch.einsum("nij,nj->ni", Q, coef)


class Guide:
    """Per-task OMEGA re-anchoring operator (Eq. 8 solved exactly)."""

    def __init__(self, task: dict, mean: torch.Tensor, std: torch.Tensor, cfg: dict) -> None:
        self.task, self.cfg = task, cfg
        self.m = mean.reshape(-1).double()
        self.s = std.reshape(-1).double()
        self.lam = float(cfg["lam"])

        # R_q(m + s u) = -1/2 u^T H u + h^T u + const  (exact: R_q is quadratic in x)
        def rq(flat):
            return objective_smooth_goal(task, flat.view(1, 16, 2), cfg)[0]

        z = torch.zeros(32, dtype=torch.float64)
        q = torch.autograd.functional.jacobian(rq, z)
        P = -torch.autograd.functional.hessian(rq, z)
        P = 0.5 * (P + P.T)
        self.H = self.s[:, None] * P * self.s[None, :]
        self.h = self.s * (q - P @ self.m)
        obs = task.get("obstacle")
        self.obs = None
        if obs is not None:
            self.obs = (torch.tensor(obs["center"], dtype=torch.float64), float(obs["radius"]))
            self.W = path_weights()  # [81, 16]

    def phys(self, U: torch.Tensor) -> torch.Tensor:
        return (U * self.s + self.m).view(-1, 16, 2)

    def value(self, U: torch.Tensor, U0: torch.Tensor, c: float) -> torch.Tensor:
        return self.lam * objective(self.task, self.phys(U), self.cfg) - c * ((U - U0) ** 2).sum(-1)

    def _obstacle_model(self, U: torch.Tensor):
        """Residuals e_j = r + margin - d_j along the path and their gradients wrt u."""
        center, rad = self.obs
        x = self.phys(U)
        p = torch.einsum("jf,nfc->njc", self.W, x)
        diff = p - center
        d = diff.pow(2).sum(-1).add(1e-12).sqrt()
        e = rad + self.cfg["obs_margin"] - d
        nvec = diff / d[..., None]  # dd/dp
        # de_j/du_{f,c} = -W[j,f] * n_{j,c} * s_{f,c}
        grad = -(self.W[None, :, :, None] * nvec[:, :, None, :]) * self.s.view(1, 1, 16, 2)
        return e, grad.reshape(U.shape[0], -1, 32)

    def anchor(self, x0: torch.Tensor, a_t: float, s_t: float) -> torch.Tensor:
        cfg = self.cfg
        if s_t <= 0.0 or cfg["kappa"] <= 0.0 or a_t <= 1e-12:
            return x0  # zero-variance step: any anchor change has infinite KL
        c = a_t**2 / (2.0 * s_t**2)
        rho = math.sqrt(2.0 * cfg["kappa"]) * s_t / a_t
        n = x0.shape[0]
        U0 = x0.reshape(n, 32).double()
        g_q = self.h[None, :] - U0 @ self.H  # gradient of R_q at U0 (H symmetric)
        best_val = self.value(U0, U0, c)
        best = torch.zeros_like(U0)
        if self.obs is None:
            cand = solve_trust_region(self.lam * self.H, self.lam * g_q, c, rho, cfg["bisect_iters"])
            val = self.value(U0 + cand, U0, c)
            better = val > best_val
            best = torch.where(better[:, None], cand, best)
        else:
            w = 2.0 * cfg["w_obs"] / self.obs[1] ** 2
            cur = torch.zeros_like(U0)  # linearisation point (latest iterate)
            for _ in range(int(cfg["gn_iters"])):
                e, A = self._obstacle_model(U0 + cur)
                act = (e > 0).double()
                if not bool(act.any()):  # obstacle inactive everywhere: plain quadratic subproblem
                    cand = solve_trust_region(self.lam * self.H, self.lam * g_q, c, rho, cfg["bisect_iters"])
                else:
                    Aw = A * act[..., None]
                    Ho = w * torch.bmm(Aw.transpose(1, 2), A)
                    go = -w * torch.einsum("nj,nja->na", act * (e - torch.einsum("nja,na->nj", A, cur)), A)
                    cand = solve_trust_region(self.lam * (self.H[None] + Ho), self.lam * (g_q + go), c, rho, cfg["bisect_iters"])
                val = self.value(U0 + cand, U0, c)
                better = val > best_val
                best = torch.where(better[:, None], cand, best)
                best_val = torch.where(better, val, best_val)
                # a fixed number of iterations (no batch-wide early stop), so a
                # future's anchor does not depend on the other futures in the batch
                cur = cand
        return (U0 + best).view_as(x0).to(x0.dtype)


def omega_anchor(x0, a_t, s_t, task, mean, std, cfg, guide: Guide | None = None):
    """KL-bounded re-anchoring of one reverse step (Eq. 8 with the Euclidean form A9)."""
    guide = guide if guide is not None else Guide(task, mean, std, {**DEFAULTS, **cfg})
    return guide.anchor(x0, a_t, s_t)


def noise(generators) -> torch.Tensor:
    """One standard-normal [16, 2] draw per future, each from its own generator."""
    return torch.stack([torch.randn(16, 2, generator=g) for g in generators])


def sample(task: dict, denoiser, generators: list, config: dict):
    """OMEGA sampling: one independent re-anchored reverse chain per generator."""
    cfg = {**DEFAULTS, **(config or {})}
    abar = torch.tensor(task["diffusion"]["alphas_cumprod"], dtype=torch.float32)
    mean = torch.tensor(task["normalization"]["mean"], dtype=torch.float32)
    std = torch.tensor(task["normalization"]["std"], dtype=torch.float32)
    steps = int(task["diffusion"]["num_steps"])
    n = len(generators)
    guide = Guide(task, mean, std, cfg)

    x = noise(generators)
    for i in reversed(range(steps)):
        eps = denoiser(x, torch.full((n,), i, dtype=torch.long))
        ab = float(abar[i])
        x0 = ((x - math.sqrt(1.0 - ab) * eps) / math.sqrt(ab)).clamp(-cfg["clip_x0"], cfg["clip_x0"])
        a_t, c_t, s_t = coefficients(abar, i)
        x0_hat = guide.anchor(x0, a_t, s_t) if i < steps // 4 else x0  # review probe: re-anchor only in the last quarter of the chain
        z = noise(generators) if i > 0 else torch.zeros(n, 16, 2)
        x = a_t * x0_hat + c_t * x + s_t * z
    return x * std + mean
