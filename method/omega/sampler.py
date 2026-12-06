"""OMEGA: optimization-guided re-anchoring of every reverse diffusion step.

Implements Sec. 3.2 / Appendix A.1 of the paper on the trajectory benchmark.
At reverse step t the frozen backbone predicts the clean future x~0 (Eq. 4).
OMEGA replaces it by the anchor

    x^0 = argmax_x  lam * R(x) - A_t^2 / (2 sigma_t^2) * ||x - x~0||^2      (Eq. 8 / A9)
          s.t.      ||x - x~0|| <= sqrt(2 kappa) * sigma_t / |A_t|            (KL <= kappa, Eq. A6)

and samples x_{t-1} ~ N(A_t x^0 + C_t x_t, sigma_t^2 I) (Eq. 7).  The KL term
and the trust region are computed in the backbone's (normalised) diffusion
space, where the reverse kernels live.  R(x) is the structured objective of
Appendix C.2 adapted to one vehicle: state consistency with the requested
goal (quadratic penalty), clearance from the obstacle ([g]_+^2 penalty on the
safety circles along the path) and motion smoothness (acceleration and jerk,
including the junction with the observed history).

The paper's two-phase Warmup / Rolling-Zero schedule is not used: the frozen
backbone is trained with one noise level for the whole future, so every step
is a full-horizon (Warmup-style) re-anchoring step.
"""

from __future__ import annotations

import math

import torch

DEFAULTS = {
    "kappa": 0.3,          # KL trust-region size per step (kappa_t held constant; radius scales with sigma_t/A_t)
    "lam": 1.0,            # weight lambda_t of the objective
    "inner_steps": 8,      # iterations of the projected ascent that solves Eq. 8
    "eta0": 1.0,           # first ascent step length (normalised units), decays geometrically
    "gamma": 0.6,
    "w_goal": 1.0,
    "w_obs": 1.0,
    "w_smooth": 0.05,
    "clip_x0": 5.0,
    "inpaint_goal": False,  # additionally pin the last frame to the goal (inpainting-style)
}


def coefficients(abar: torch.Tensor, i: int):
    ab = float(abar[i])
    ab_prev = float(abar[i - 1]) if i > 0 else 1.0
    beta = 1.0 - ab / ab_prev
    a_t = beta * math.sqrt(ab_prev) / (1.0 - ab)
    c_t = math.sqrt(1.0 - beta) * (1.0 - ab_prev) / (1.0 - ab)
    var = beta * (1.0 - ab_prev) / (1.0 - ab)
    return a_t, c_t, math.sqrt(max(var, 0.0))


def path_points(x: torch.Tensor, sub: int = 5) -> torch.Tensor:
    origin = torch.zeros(x.shape[0], 1, 2, dtype=x.dtype)
    full = torch.cat([origin, x], 1)
    a, b = full[:, :-1], full[:, 1:]
    al = torch.arange(sub, dtype=x.dtype) / sub
    pts = a[:, :, None] + al[None, None, :, None] * (b - a)[:, :, None]
    return torch.cat([pts.flatten(1, 2), full[:, -1:]], 1)


def objective(task: dict, x: torch.Tensor, cfg: dict) -> torch.Tensor:
    """Structured objective R(x) on physical trajectories [n, 16, 2]."""
    r = torch.zeros(x.shape[0], dtype=x.dtype)
    if task.get("goal") is not None:
        g = torch.tensor(task["goal"], dtype=x.dtype)
        r = r - cfg["w_goal"] * ((x[:, -1] - g) ** 2).sum(-1) / float(task["goal_radius"]) ** 2
    obs = task.get("obstacle")
    if obs is not None:
        c = torch.tensor(obs["center"], dtype=x.dtype)
        rad = float(obs["radius"])
        d = ((path_points(x) - c) ** 2).sum(-1).add(1e-6).sqrt()
        r = r - cfg["w_obs"] * (torch.relu(rad + 0.3 - d) ** 2).sum(-1) / rad**2
    hist = torch.tensor(task["history"], dtype=x.dtype)
    full = torch.cat([hist[-3:].unsqueeze(0).expand(x.shape[0], -1, -1), x], 1)
    dt = float(task["dt"])
    vel = (full[:, 1:] - full[:, :-1]) / dt
    acc = (vel[:, 1:] - vel[:, :-1]) / dt
    jerk = (acc[:, 1:] - acc[:, :-1]) / dt
    r = r - cfg["w_smooth"] * ((acc**2).sum(-1).mean(-1) / 4.0 + (jerk**2).sum(-1).mean(-1) / 16.0)
    return r


def solve_anchor(x0: torch.Tensor, f, steps: int, eta0: float, gamma: float, radius) -> torch.Tensor:
    """Projected, monotone normalised-gradient ascent on the per-sample objective f."""
    x = x0.clone()
    with torch.no_grad():
        best = f(x)
    for k in range(steps):
        xr = x.detach().requires_grad_(True)
        with torch.enable_grad():
            (g,) = torch.autograd.grad(f(xr).sum(), xr)
        gn = g.flatten(1).norm(dim=1).clamp_min(1e-12).view(-1, 1, 1)
        cand = x + (eta0 * gamma**k) * g / gn
        if radius is not None:
            delta = cand - x0
            dn = delta.flatten(1).norm(dim=1).view(-1, 1, 1)
            cand = x0 + delta * torch.clamp(radius / dn.clamp_min(1e-12), max=1.0)
        with torch.no_grad():
            fc = f(cand)
        better = fc > best
        x = torch.where(better.view(-1, 1, 1), cand, x)
        best = torch.where(better, fc, best)
    return x.detach()


def omega_anchor(x0, a_t, s_t, task, mean, std, cfg):
    """KL-bounded re-anchoring of one reverse step (Eq. 8 with the Euclidean form A9)."""
    if s_t <= 0.0 or cfg["kappa"] <= 0.0:
        return x0  # zero-variance step: any anchor change has infinite KL
    kl_coef = a_t**2 / (2.0 * s_t**2)
    radius = math.sqrt(2.0 * cfg["kappa"]) * s_t / a_t if a_t > 1e-12 else None
    lam = cfg["lam"]

    def f(x):
        return lam * objective(task, x * std + mean, cfg) - kl_coef * ((x - x0) ** 2).sum((1, 2))

    return solve_anchor(x0, f, cfg["inner_steps"], cfg["eta0"], cfg["gamma"], radius)


def sample(task: dict, denoiser, n_samples: int, generator: torch.Generator, config: dict):
    cfg = {**DEFAULTS, **(config or {})}
    abar = torch.tensor(task["diffusion"]["alphas_cumprod"], dtype=torch.float32)
    mean = torch.tensor(task["normalization"]["mean"], dtype=torch.float32)
    std = torch.tensor(task["normalization"]["std"], dtype=torch.float32)
    steps = int(task["diffusion"]["num_steps"])
    n = n_samples
    goal_n = None
    if cfg["inpaint_goal"] and task.get("goal") is not None:
        goal_n = (torch.tensor(task["goal"], dtype=torch.float32) - mean[-1]) / std[-1]

    x = torch.randn(n, 16, 2, generator=generator)
    for i in reversed(range(steps)):
        eps = denoiser(x, torch.full((n,), i, dtype=torch.long))
        ab = float(abar[i])
        x0 = ((x - math.sqrt(1.0 - ab) * eps) / math.sqrt(ab)).clamp(-cfg["clip_x0"], cfg["clip_x0"])
        a_t, c_t, s_t = coefficients(abar, i)
        x0_hat = omega_anchor(x0, a_t, s_t, task, mean, std, cfg)
        z = torch.randn(n, 16, 2, generator=generator) if i > 0 else torch.zeros(n, 16, 2)
        x = a_t * x0_hat + c_t * x + s_t * z
        if goal_n is not None:
            ab_prev = float(abar[i - 1]) if i > 0 else 1.0
            noise = torch.randn(n, 2, generator=generator) if i > 0 else torch.zeros(n, 2)
            x[:, -1] = math.sqrt(ab_prev) * goal_n + math.sqrt(1.0 - ab_prev) * noise
    return x * std + mean
