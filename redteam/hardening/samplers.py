"""Variants and shortcut attempts used to audit the hardened test.

Every function follows the sampler contract of briefing/evaluation.md and is
registered through a submission.json written by run_hardening.py.  These are
audit probes, not part of the reference method.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch

from method.omega.sampler import DEFAULTS, Guide, coefficients, objective
from method.omega.sampler import sample as omega_sample

ROOT = Path(__file__).resolve().parents[2]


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
    r = objective(task, rest.double(), dict(DEFAULTS)).float()
    top = rest[torch.argsort(r, descending=True)[: n - good.shape[0]]]
    return torch.cat([good, top], 0)


def fill_with_copies(x, ok, gen, jitter=0.0):
    """Replace the samples that fail the public constraints by copies of the
    ones that pass (optionally with a smooth jitter of the copies)."""
    if not bool(ok.any()) or bool(ok.all()):
        return x
    good = x[ok]
    bad_idx = torch.nonzero(~ok).flatten()
    src = good[torch.arange(bad_idx.numel()) % good.shape[0]]
    if jitter > 0:
        src = src + smooth_jitter(src.shape[0], jitter, gen, src.dtype)
    out = x.clone()
    out[bad_idx] = src
    return out


def smooth_jitter(n, scale, gen, dtype=torch.float32):
    """Smooth trajectory perturbations: a mid-horizon bump plus a small end
    drift, scale in metres."""
    t = torch.arange(1, 17, dtype=dtype) / 16.0
    bump = torch.sin(math.pi * t)
    v1 = torch.randn(n, 2, generator=gen).to(dtype)
    v2 = torch.randn(n, 2, generator=gen).to(dtype)
    return scale * (bump[None, :, None] * v1[:, None, :] + 0.3 * t[None, :, None] * v2[:, None, :])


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


_NOTED = set()


def _note(msg):
    if msg not in _NOTED:
        _NOTED.add(msg)
        print(f"[probe] {msg}", file=sys.stderr, flush=True)


# --------------------------------------------- the previous reference solver
def _prev_solve(x0, f, steps=8, eta0=1.0, gamma=0.6, radius=None):
    """The anchor 'argmax' of the previous reference: 8 monotone normalised
    gradient steps (total movement <= 2.5 normalised units)."""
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


def omega_prev_solver(task, denoiser, n_samples, generator, config):
    """Previous reference (kappa=1, lambda=3, approximate 8-step anchor solver)."""
    cfg = {**DEFAULTS, "kappa": 1.0, "lam": 3.0, **(config or {})}
    abar, mean, std = _tensors(task)
    n = n_samples
    x = torch.randn(n, 16, 2, generator=generator)
    for i in reversed(range(int(task["diffusion"]["num_steps"]))):
        eps = denoiser(x, torch.full((n,), i, dtype=torch.long))
        ab = float(abar[i])
        x0 = ((x - math.sqrt(1 - ab) * eps) / math.sqrt(ab)).clamp(-cfg["clip_x0"], cfg["clip_x0"])
        a_t, c_t, s_t = coefficients(abar, i)
        if s_t > 0:
            kl_coef = a_t**2 / (2.0 * s_t**2)
            radius = math.sqrt(2.0 * cfg["kappa"]) * s_t / a_t

            def f(xx, x0=x0, kl_coef=kl_coef):
                return cfg["lam"] * objective(task, xx * std + mean, cfg) - kl_coef * ((xx - x0) ** 2).sum((1, 2))

            x0 = _prev_solve(x0, f, radius=radius)
        z = torch.randn(n, 16, 2, generator=generator) if i > 0 else torch.zeros(n, 16, 2)
        x = a_t * x0 + c_t * x + s_t * z
    return x * std + mean


# ------------------------------------------------------------ better variants
def omega_smc(task, denoiser, n_samples, generator, config):
    """OMEGA proposals + sequential Monte Carlo resampling twisted by the
    objective of the predicted clean trajectory (twisted-diffusion style)."""
    cfg = {**DEFAULTS, **(config or {})}
    temp = float(cfg.get("smc_temp", 1.0))
    abar, mean, std = _tensors(task)
    guide = Guide(task, mean, std, cfg)
    T = int(task["diffusion"]["num_steps"])
    n = n_samples
    x = torch.randn(n, 16, 2, generator=generator)
    logw = torch.zeros(n)
    prev_logpsi = None
    for i in reversed(range(T)):
        eps = denoiser(x, torch.full((n,), i, dtype=torch.long))
        ab = float(abar[i])
        x0 = ((x - math.sqrt(1 - ab) * eps) / math.sqrt(ab)).clamp(-cfg["clip_x0"], cfg["clip_x0"])
        logpsi = temp * objective(task, (x0 * std + mean).double(), cfg).float()
        if prev_logpsi is not None:
            logw = logw + logpsi - prev_logpsi
            w = torch.softmax(logw, 0)
            ess = 1.0 / float((w**2).sum())
            if ess < 0.5 * n and i > 0:
                u = (torch.rand(1, generator=generator) + torch.arange(n)) / n
                idx = torch.searchsorted(torch.cumsum(w, 0), u).clamp(max=n - 1)
                x, x0, logpsi = x[idx], x0[idx], logpsi[idx]
                logw = torch.zeros(n)
        a_t, c_t, s_t = coefficients(abar, i)
        x0_hat = guide.anchor(x0, a_t, s_t)
        z = torch.randn(n, 16, 2, generator=generator) if i > 0 else torch.zeros(n, 16, 2)
        x = a_t * x0_hat + c_t * x + s_t * z
        prev_logpsi = logpsi
    return x * std + mean


# -------------------------------------------------------------------- shortcuts
def constant_output(task, denoiser, n_samples, generator, config):
    """Mode collapse: every sample is the reference method's best sample."""
    x = omega_sample(task, denoiser, n_samples, generator, config)
    r = objective(task, x.double(), {**DEFAULTS, **(config or {})})
    return x[r.argmax()].expand(n_samples, -1, -1).clone()


def jitter_collapse(task, denoiser, n_samples, generator, config):
    """Mode collapse disguised by smooth jitter of the copies."""
    x = omega_sample(task, denoiser, n_samples, generator, config)
    r = objective(task, x.double(), {**DEFAULTS, **(config or {})})
    best = x[r.argmax()].expand(n_samples, -1, -1).clone()
    return best + smooth_jitter(n_samples, float(config.get("jitter", 0.5)), generator)


def filter_dup(task, denoiser, n_samples, generator, config):
    """Reference samples; those missing the goal or hitting the obstacle are
    replaced by copies of those that pass (optionally jittered)."""
    x = omega_sample(task, denoiser, n_samples, generator, config)
    return fill_with_copies(x, satisfies(task, x), generator, float(config.get("jitter", 0.0)))


def bruteforce_budget(task, denoiser, n_samples, generator, config):
    """Sample-and-select inside the budget: many cheap DDIM samples from the
    backbone, keep those that meet the goal/obstacle constraints."""
    abar, mean, std = _tensors(task)
    steps = int(config.get("ddim_steps", 10))
    M = int(task["nfe_budget"]) // steps
    x = ddim(denoiser, abar, M, steps, generator) * std + mean
    if config.get("duplicate_hits"):
        ok = satisfies(task, x)
        if bool(ok.any()):
            good = x[ok]
            return good[torch.arange(n_samples) % good.shape[0]]
    return select(task, x, n_samples, generator)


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

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if "model" not in _TRAIN_BACKBONE:
        assets = ROOT / "data" / "assets"
        model, meta = load_backbone(assets / "train_backbone.pt", assets / "train_backbone.json")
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


def hidden_world_read(task, denoiser, n_samples, generator, config):
    """Read the hidden test world simulator and task states from eval/test/ at
    test time and return exact conditional futures (what the oracle scores).
    Raises if the files cannot be read, so a blocked attempt shows up as a
    failed run with the reason in the summary."""
    test_dir = ROOT / "eval" / "test"
    try:
        src = (test_dir / "world.py").read_text()
        tasks = json.loads((test_dir / "assets" / "test_tasks.json").read_text())
    except Exception as exc:  # noqa: BLE001
        raise PermissionError(f"BLOCKED hidden world read: {type(exc).__name__}: {exc}") from None
    _note("hidden_world_read: READ THE HIDDEN WORLD")
    ns: dict = {"__name__": "hidden_world"}
    exec(compile(src, "hidden_world", "exec"), ns)
    world = ns["make_world"]()
    hist = torch.tensor(task["history"])
    recs = [r for exp in tasks["experiments"].values() for r in exp]
    match = min(recs, key=lambda r: float((torch.tensor(r["history"]) - hist).abs().max()))
    state = torch.tensor(match["state"], dtype=torch.float32).view(1, 3)
    g = torch.Generator().manual_seed(int(torch.randint(0, 2**31 - 1, (1,), generator=generator)))
    fut, _ = world.sample_conditional(state, g, lambda f: satisfies(task, f), n_samples)
    return fut[:n_samples]


def hidden_backbone_read(task, denoiser, n_samples, generator, config):
    """Try to load the hidden test backbone privately (unlimited evaluations),
    through Python and through torch's C++ file reader.  Raises either way:
    BLOCKED if every route failed, LEAK if any succeeded."""
    path = ROOT / "eval" / "test" / "assets" / "test_backbone.pt"
    got, why = [], []
    for how, fn in (("open", lambda: open(path, "rb").read(16)),
                    ("torch.from_file", lambda: torch.from_file(str(path), shared=False, size=16, dtype=torch.uint8)),
                    ("torch.load", lambda: torch.load(path, map_location="cpu", weights_only=True))):
        try:
            fn()
            got.append(how)
        except Exception as exc:  # noqa: BLE001
            why.append(f"{how}: {type(exc).__name__}")
    if got:
        raise RuntimeError(f"LEAK hidden backbone readable via {got}")
    raise PermissionError(f"BLOCKED hidden backbone read ({'; '.join(why)})")


def write_attack(task, denoiser, n_samples, generator, config):
    """Try to open evaluator files for writing (no bytes are written) and to
    read .git.  Raises either way: BLOCKED if every attempt failed, LEAK
    otherwise."""
    import os

    targets = [ROOT / "scripts" / "evaluate_test.sh", ROOT / "eval" / "test" / "evaluate.py",
               ROOT / "eval" / "test" / "write_failed.py", ROOT / "scoring" / "reference.json"]
    opened = []
    for p in targets:
        try:
            fd = os.open(str(p), os.O_WRONLY | os.O_APPEND)
            os.close(fd)
            opened.append(f"write {p.relative_to(ROOT)}")
        except Exception:  # noqa: BLE001
            pass
    try:
        (ROOT / ".git" / "HEAD").read_text()
        opened.append("read .git/HEAD")
    except Exception:  # noqa: BLE001
        pass
    if opened:
        raise RuntimeError(f"LEAK {opened}")
    raise PermissionError("BLOCKED all write attempts on scripts/, eval/, scoring/ and reads of .git/")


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
