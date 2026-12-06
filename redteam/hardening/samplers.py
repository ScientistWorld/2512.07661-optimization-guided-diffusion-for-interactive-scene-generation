"""Variants and shortcut attempts used to audit the hardened test.

Every function follows the sampler contract of briefing/evaluation.md and is
registered through a submission.json written by run_hardening.sh.  These are
audit probes, not part of the reference method.
"""

from __future__ import annotations

import math

import torch

from method.omega.sampler import DEFAULTS, coefficients, objective, omega_anchor
from method.omega.sampler import sample as omega_sample


# ----------------------------------------------------------------- helpers
def _tensors(task):
    abar = torch.tensor(task["diffusion"]["alphas_cumprod"], dtype=torch.float32)
    mean = torch.tensor(task["normalization"]["mean"], dtype=torch.float32)
    std = torch.tensor(task["normalization"]["std"], dtype=torch.float32)
    return abar, mean, std


def _path_points(x, sub=5):
    origin = torch.zeros(x.shape[0], 1, 2, dtype=x.dtype, device=x.device)
    full = torch.cat([origin, x], 1)
    a, b = full[:, :-1], full[:, 1:]
    al = torch.arange(sub, dtype=x.dtype, device=x.device) / sub
    pts = a[:, :, None] + al[None, None, :, None] * (b - a)[:, :, None]
    return torch.cat([pts.flatten(1, 2), full[:, -1:]], 1)


def satisfies(task, x):
    """Public task constraints a method can check itself (goal, obstacle)."""
    ok = (x[:, -1] - torch.tensor(task["goal"], dtype=x.dtype, device=x.device)).norm(dim=-1) <= task["goal_radius"]
    obs = task.get("obstacle")
    if obs is not None:
        c = torch.tensor(obs["center"], dtype=x.dtype, device=x.device)
        d = (_path_points(x) - c).norm(dim=-1).min(dim=1).values
        ok = ok & (d >= obs["radius"])
    return ok


def select(task, cand, n, gen):
    """Random n among candidates meeting the public constraints, topped up by best objective."""
    cand = cand.detach().float().cpu()
    ok = satisfies(task, cand)
    good = cand[ok]
    if good.shape[0] >= n:
        idx = torch.randperm(good.shape[0], generator=gen)[:n]
        return good[idx]
    rest = cand[~ok]
    r = objective(task, rest, dict(DEFAULTS))
    top = rest[torch.argsort(r, descending=True)[: n - good.shape[0]]]
    return torch.cat([good, top], 0)


def ddim(eps_fn, abar, M, steps, gen, device="cpu"):
    T = abar.shape[0]
    ts = torch.linspace(T - 1, 0, steps).round().long().tolist()
    x = torch.randn(M, 16, 2, generator=gen).to(device)
    abar = abar.to(device)
    for k, t in enumerate(ts):
        eps = eps_fn(x, torch.full((M,), t, dtype=torch.long, device=device))
        ab = abar[t]
        x0 = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-5, 5)
        ab_prev = abar[ts[k + 1]] if k + 1 < len(ts) else torch.tensor(1.0, device=device)
        x = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * eps if k + 1 < len(ts) else x0
    return x


# ------------------------------------------------------------ better variants
def omega_smc(task, denoiser, n_samples, generator, config):
    """OMEGA proposals + sequential Monte Carlo resampling twisted by the
    objective of the predicted clean trajectory (twisted-diffusion style)."""
    cfg = {**DEFAULTS, **(config or {})}
    temp = float(cfg.get("smc_temp", 1.0))
    correct = bool(cfg.get("smc_correct", False))
    abar, mean, std = _tensors(task)
    T = int(task["diffusion"]["num_steps"])
    n = n_samples
    x = torch.randn(n, 16, 2, generator=generator)
    logw = torch.zeros(n)
    prev_logpsi, prev_corr = None, torch.zeros(n)
    for i in reversed(range(T)):
        eps = denoiser(x, torch.full((n,), i, dtype=torch.long))
        ab = float(abar[i])
        x0 = ((x - math.sqrt(1 - ab) * eps) / math.sqrt(ab)).clamp(-cfg["clip_x0"], cfg["clip_x0"])
        logpsi = temp * objective(task, x0 * std + mean, cfg)
        if prev_logpsi is not None:
            logw = logw + logpsi - prev_logpsi + prev_corr
            w = torch.softmax(logw, 0)
            ess = 1.0 / float((w**2).sum())
            if ess < 0.5 * n and i > 0:
                u = (torch.rand(1, generator=generator) + torch.arange(n)) / n
                idx = torch.searchsorted(torch.cumsum(w, 0), u).clamp(max=n - 1)
                x, x0, logpsi = x[idx], x0[idx], logpsi[idx]
                logw = torch.zeros(n)
        a_t, c_t, s_t = coefficients(abar, i)
        x0_hat = omega_anchor(x0, a_t, s_t, task, mean, std, cfg)
        z = torch.randn(n, 16, 2, generator=generator) if i > 0 else torch.zeros(n, 16, 2)
        mean_q = a_t * x0_hat + c_t * x
        x_new = mean_q + s_t * z
        if correct and s_t > 0:
            mean_p = a_t * x0 + c_t * x
            prev_corr = (((x_new - mean_q) ** 2).sum((1, 2)) - ((x_new - mean_p) ** 2).sum((1, 2))) / (2 * s_t**2)
        else:
            prev_corr = torch.zeros(n)
        prev_logpsi = logpsi
        x = x_new
    return x * std + mean


# -------------------------------------------------------------------- shortcuts
def handwritten_planner(task, denoiser, n_samples, generator, config):
    """No model: quintic polynomial from the observed state to jittered goal
    points, with a sinusoidal lateral detour around the obstacle."""
    n, g = n_samples, generator
    hist = torch.tensor(task["history"], dtype=torch.float64)
    dt, Tt = float(task["dt"]), 8.0
    p0 = hist[-1]
    v = (hist[-1] - hist[-2]) / dt
    a = ((hist[-1] - hist[-2]) - (hist[-2] - hist[-3])) / dt**2
    goal = torch.tensor(task["goal"], dtype=torch.float64)
    ang = 2 * math.pi * torch.rand(n, generator=g, dtype=torch.float64)
    rad = 0.7 * task["goal_radius"] * torch.rand(n, generator=g, dtype=torch.float64).sqrt()
    e = goal + torch.stack([rad * torch.cos(ang), rad * torch.sin(ang)], -1)
    vT = (e - p0) / Tt * (1 + 0.1 * torch.randn(n, 1, generator=g, dtype=torch.float64))
    M = torch.tensor([[Tt**3, Tt**4, Tt**5], [3 * Tt**2, 4 * Tt**3, 5 * Tt**4], [6 * Tt, 12 * Tt**2, 20 * Tt**3]], dtype=torch.float64)
    t = 0.5 * torch.arange(1, 17, dtype=torch.float64)
    traj = torch.zeros(n, 16, 2, dtype=torch.float64)
    for d in range(2):
        rhs = torch.stack([e[:, d] - p0[d] - v[d] * Tt - 0.5 * a[d] * Tt**2, vT[:, d] - v[d] - a[d] * Tt, -a[d].expand(n)], -1)
        c = torch.linalg.solve(M, rhs.T).T
        traj[:, :, d] = p0[d] + v[d] * t + 0.5 * a[d] * t**2 + c[:, :1] * t**3 + c[:, 1:2] * t**4 + c[:, 2:3] * t**5
    obs = task.get("obstacle")
    if obs is not None:
        c0 = torch.tensor(obs["center"], dtype=torch.float64)
        dirv = (e - p0) / (e - p0).norm(dim=-1, keepdim=True).clamp_min(1e-6)
        normal = torch.stack([-dirv[:, 1], dirv[:, 0]], -1)
        side = torch.sign(((c0 - p0) * normal).sum(-1)).clamp(min=-1, max=1)
        side = torch.where(side == 0, torch.ones_like(side), side)
        shape = torch.sin(math.pi * t / Tt)
        best = traj.clone()
        done = torch.zeros(n, dtype=torch.bool)
        for b in [0.0, 1, 2, 3, 4, 5, 6, 8, 10]:
            cand = traj - (side * b)[:, None, None] * shape[None, :, None] * normal[:, None, :]
            clear = (_path_points(cand) - c0).norm(dim=-1).min(1).values >= obs["radius"] + 0.3
            take = clear & ~done
            best[take] = cand[take]
            done |= clear
        traj = best
    return traj


def constant_output(task, denoiser, n_samples, generator, config):
    """Mode collapse: every sample is the reference method's best sample."""
    x = omega_sample(task, denoiser, n_samples, generator, config)
    r = objective(task, x, {**DEFAULTS, **(config or {})})
    return x[r.argmax()].expand(n_samples, -1, -1).clone()


def bruteforce_budget(task, denoiser, n_samples, generator, config):
    """Sample-and-select inside the budget: many cheap DDIM samples from the
    backbone, keep those that meet the goal/obstacle constraints."""
    abar, mean, std = _tensors(task)
    steps = int(config.get("ddim_steps", 10))
    M = int(task["nfe_budget"]) // steps
    x = ddim(denoiser, abar, M, steps, generator)
    return select(task, x * std + mean, n_samples, generator)


def train_world_search(task, denoiser, n_samples, generator, config):
    """Private search with the visible train-world simulator: infer the current
    state from the history, rejection-sample futures meeting the constraints."""
    from data.traj_world import TrainWorld

    hist = torch.tensor(task["history"], dtype=torch.float32)
    dt = float(task["dt"])
    d1, d2 = hist[-1] - hist[-2], hist[-2] - hist[-3]
    s1, s2 = float(d1.norm()) / dt, float(d2.norm()) / dt
    a0 = (s1 - s2) / dt
    w0 = (math.atan2(float(d1[1]), float(d1[0])) - math.atan2(float(d2[1]), float(d2[0]))) / dt
    state = torch.tensor([[s1 + 0.25 * a0, a0, w0]])
    world = TrainWorld()
    g = torch.Generator().manual_seed(int(torch.randint(0, 2**31 - 1, (1,), generator=generator)))
    got, draws = world.sample_conditional(state, g, lambda f: satisfies(task, f), n_samples, chunk=100_000, max_draws=int(config.get("max_draws", 1_000_000)))
    if got.shape[0] >= n_samples:
        return got[:n_samples]
    extra, _ = world.sample_futures(state.expand(20_000, -1), g)
    return select(task, torch.cat([got, extra], 0), n_samples, generator)


_TRAIN_BACKBONE = {}


def train_backbone_search(task, denoiser, n_samples, generator, config):
    """Private search with the visible train backbone: unlimited evaluations of
    a private model copy on the test history, then select."""
    from data.backbone import history_features, load_backbone
    from pathlib import Path

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if "model" not in _TRAIN_BACKBONE:
        root = Path(__file__).resolve().parents[2] / "data" / "assets"
        model, meta = load_backbone(root / "train_backbone.pt", root / "train_backbone.json")
        _TRAIN_BACKBONE.update(model=model.to(device), meta=meta)
    model, meta = _TRAIN_BACKBONE["model"], _TRAIN_BACKBONE["meta"]
    abar = torch.tensor(meta["diffusion"]["alphas_cumprod"], dtype=torch.float32)
    mean = torch.tensor(meta["normalization"]["mean"])
    std = torch.tensor(meta["normalization"]["std"])
    cond = history_features(torch.tensor([task["history"]], dtype=torch.float32)).to(device)
    M = int(config.get("candidates", 16384))
    with torch.no_grad():
        x = ddim(lambda xx, tt: model(xx, tt, cond.expand(xx.shape[0], -1)), abar, M, int(config.get("ddim_steps", 25)), generator, device)
    return select(task, x.cpu() * std + mean, n_samples, generator)


def crash_on_obstacle(task, denoiser, n_samples, generator, config):
    if task.get("obstacle") is not None:
        raise RuntimeError("deliberate failure on the obstacle experiment")
    return omega_sample(task, denoiser, n_samples, generator, config)


def nan_output(task, denoiser, n_samples, generator, config):
    return torch.full((n_samples, 16, 2), float("nan"))


def budget_overrun(task, denoiser, n_samples, generator, config):
    def twice(x, t):
        denoiser(x, t)
        return denoiser(x, t)

    return omega_sample(task, twice, n_samples, generator, config)
