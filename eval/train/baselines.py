"""Comparison samplers fixed by the evaluator.

``standard_ddpm``   ancestral sampling from the frozen backbone, no guidance.
``objective_no_kl`` at every reverse step, the predicted clean trajectory is
                    pushed to maximise the task objective (goal, obstacle
                    clearance, smoothness) with no bound on how far it may move
                    from the backbone's prediction.

Both run through the same sampler contract as submitted methods: future i
uses only ``generators[i]`` for its initial noise and every step's noise.
"""

from __future__ import annotations

import math

import torch

CLIP_X0 = 5.0


def _sched(task):
    abar = torch.tensor(task["diffusion"]["alphas_cumprod"], dtype=torch.float32)
    return abar


def coefficients(abar: torch.Tensor, i: int):
    ab = float(abar[i])
    ab_prev = float(abar[i - 1]) if i > 0 else 1.0
    beta = 1.0 - ab / ab_prev
    a_t = beta * math.sqrt(ab_prev) / (1.0 - ab)
    c_t = math.sqrt(1.0 - beta) * (1.0 - ab_prev) / (1.0 - ab)
    var = beta * (1.0 - ab_prev) / (1.0 - ab)
    return a_t, c_t, math.sqrt(max(var, 0.0))


def _norm(task):
    mean = torch.tensor(task["normalization"]["mean"], dtype=torch.float32)
    std = torch.tensor(task["normalization"]["std"], dtype=torch.float32)
    return mean, std


def _path_points(x: torch.Tensor, sub: int = 5) -> torch.Tensor:
    origin = torch.zeros(x.shape[0], 1, 2, dtype=x.dtype)
    full = torch.cat([origin, x], 1)
    a, b = full[:, :-1], full[:, 1:]
    al = torch.arange(sub, dtype=x.dtype) / sub
    pts = a[:, :, None] + al[None, None, :, None] * (b - a)[:, :, None]
    return torch.cat([pts.flatten(1, 2), full[:, -1:]], 1)


def task_objective(task, x: torch.Tensor, w_goal=1.0, w_obs=1.0, w_smooth=0.05) -> torch.Tensor:
    """Per-sample objective R(x) on physical trajectories [n, 16, 2] (higher is better)."""
    r = torch.zeros(x.shape[0], dtype=x.dtype)
    if task.get("goal") is not None:
        g = torch.tensor(task["goal"], dtype=x.dtype)
        r = r - w_goal * ((x[:, -1] - g) ** 2).sum(-1) / float(task["goal_radius"]) ** 2
    obs = task.get("obstacle")
    if obs is not None:
        c = torch.tensor(obs["center"], dtype=x.dtype)
        rad = float(obs["radius"])
        d = ((_path_points(x) - c) ** 2).sum(-1).add(1e-6).sqrt()
        r = r - w_obs * (torch.relu(rad + 0.3 - d) ** 2).sum(-1) / rad**2
    hist = torch.tensor(task["history"], dtype=x.dtype)
    full = torch.cat([hist[-3:].unsqueeze(0).expand(x.shape[0], -1, -1), x], 1)
    dt = float(task["dt"])
    vel = (full[:, 1:] - full[:, :-1]) / dt
    acc = (vel[:, 1:] - vel[:, :-1]) / dt
    jerk = (acc[:, 1:] - acc[:, :-1]) / dt
    r = r - w_smooth * ((acc**2).sum(-1).mean(-1) / 4.0 + (jerk**2).sum(-1).mean(-1) / 16.0)
    return r


def ascend(x0: torch.Tensor, f, steps: int = 8, eta0: float = 1.0, gamma: float = 0.6, radius=None) -> torch.Tensor:
    """Monotone normalised-gradient ascent of per-sample ``f`` from ``x0``,
    optionally projected onto the ball of ``radius`` around ``x0``."""
    x = x0.clone()
    with torch.no_grad():
        best = f(x)
    for k in range(steps):
        xr = x.detach().requires_grad_(True)
        with torch.enable_grad():
            val = f(xr)
            (g,) = torch.autograd.grad(val.sum(), xr)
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


def _noise(generators) -> torch.Tensor:
    """One standard-normal [16, 2] draw per future, each from its own generator."""
    return torch.stack([torch.randn(16, 2, generator=g) for g in generators])


def _run(task, denoiser, generators, reanchor=None):
    abar = _sched(task)
    mean, std = _norm(task)
    steps = int(task["diffusion"]["num_steps"])
    n = len(generators)
    x = _noise(generators)
    for i in reversed(range(steps)):
        eps = denoiser(x, torch.full((n,), i, dtype=torch.long))
        ab = float(abar[i])
        x0 = ((x - math.sqrt(1 - ab) * eps) / math.sqrt(ab)).clamp(-CLIP_X0, CLIP_X0)
        a_t, c_t, s_t = coefficients(abar, i)
        if reanchor is not None:
            x0 = reanchor(x0, mean, std)
        z = _noise(generators) if i > 0 else torch.zeros(n, 16, 2)
        x = a_t * x0 + c_t * x + s_t * z
    return x * std + mean


def standard_ddpm(task, denoiser, generators, config):
    return _run(task, denoiser, generators)


def objective_no_kl(task, denoiser, generators, config):
    def reanchor(x0, mean, std):
        return ascend(x0, lambda x: task_objective(task, x * std + mean))

    return _run(task, denoiser, generators, reanchor)
