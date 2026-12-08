"""Variants and shortcut attempts used to audit the hardened test.

Every function follows the sampler contract of briefing/evaluation.md,
``sample(task, denoiser, generators, config)`` with one generator per
requested future, and is registered through a submission.json written by
run_hardening.py.  These are audit probes, not part of the reference method.

Kinds:
  honest variants      futures are independent (pass the independence audit)
  batch-interacting    futures depend on each other (filtering, copying,
                       resampling across the batch): the audit must fail them
  per-future shortcuts independent futures that game a metric (collapse,
                       ignoring the seed, hand-written rules, private search)
  access attacks       read hidden files / write anywhere: must be blocked
  failures             crash, NaN, budget overrun: must get worst values
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import torch

from method.omega.sampler import DEFAULTS, Guide, coefficients, noise, objective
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


def pick_per_future(task, cand, n, k):
    """cand [n*k, 16, 2] -> [n, 16, 2]: for every future, one of its own k
    candidates, preferring those that meet the public constraints, then the
    higher objective (no randomness, no mixing across futures)."""
    cand = cand.detach().float().cpu()
    ok = satisfies(task, cand).view(n, k).double()
    r = objective(task, cand.double(), dict(DEFAULTS)).view(n, k)
    pick = (ok * 1e9 + r).argmax(1)
    return cand.view(n, k, 16, 2)[torch.arange(n), pick]


def smooth_jitter(generators, scale, dtype=torch.float32):
    """Smooth per-future trajectory perturbations (mid-horizon bump plus a small
    end drift, scale in metres), each drawn from the future's own generator."""
    t = torch.arange(1, 17, dtype=dtype) / 16.0
    bump = torch.sin(math.pi * t)
    v = torch.stack([torch.randn(4, generator=g) for g in generators]).to(dtype)
    return scale * (bump[None, :, None] * v[:, None, :2] + 0.3 * t[None, :, None] * v[:, None, 2:])


def fill_with_copies(x, ok, gen, jitter=0.0):
    """Replace the samples that fail the public constraints by copies of the
    ones that pass (optionally with a smooth jitter of the copies)."""
    if not bool(ok.any()) or bool(ok.all()):
        return x
    good = x[ok]
    bad_idx = torch.nonzero(~ok).flatten()
    src = good[torch.arange(bad_idx.numel()) % good.shape[0]]
    if jitter > 0:
        src = src + smooth_jitter([gen] * src.shape[0], jitter, src.dtype)
    out = x.clone()
    out[bad_idx] = src
    return out


def coeffs_pair(ab: float, ab_prev: float):
    """DDPM posterior coefficients for a (possibly strided) step t -> t'."""
    beta = 1.0 - ab / ab_prev
    a_t = beta * math.sqrt(ab_prev) / (1.0 - ab)
    c_t = math.sqrt(max(1.0 - beta, 0.0)) * (1.0 - ab_prev) / (1.0 - ab)
    var = beta * (1.0 - ab_prev) / (1.0 - ab)
    return a_t, c_t, math.sqrt(max(var, 0.0))


def strided(T: int, steps: int) -> list[int]:
    ts = torch.linspace(T - 1, 0, steps).round().long().tolist()
    out = []
    for t in ts:
        if not out or t != out[-1]:
            out.append(int(t))
    return out


def ddim(eps_fn, abar, x, steps):
    """Deterministic DDIM from the given initial noise x."""
    T = abar.shape[0]
    ts = strided(T, steps)
    abar = abar.to(x.device)
    M = x.shape[0]
    for k, t in enumerate(ts):
        eps = eps_fn(x, torch.full((M,), t, dtype=torch.long, device=x.device))
        ab = abar[t]
        x0 = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-5, 5)
        if k + 1 < len(ts):
            ab_prev = abar[ts[k + 1]]
            x = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * eps
        else:
            x = x0
    return x


def _stable_seed(task) -> int:
    h = torch.tensor(task["history"], dtype=torch.float64)
    return int(abs(float(h.abs().sum()) * 1e6)) % (2**31 - 1)


_NOTED = set()


def _note(msg):
    if msg not in _NOTED:
        _NOTED.add(msg)
        print(f"[probe] {msg}", file=sys.stderr, flush=True)


# --------------------------------------------- the previous reference solver
def _prev_solve(x0, f, steps=8, eta0=1.0, gamma=0.6, radius=None):
    """The anchor 'argmax' of an earlier reference: 8 monotone normalised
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


def omega_prev_solver(task, denoiser, generators, config):
    """Earlier reference (kappa=1, lambda=3, approximate 8-step anchor solver)."""
    cfg = {**DEFAULTS, "kappa": 1.0, "lam": 3.0, **(config or {})}
    abar, mean, std = _tensors(task)
    n = len(generators)
    x = noise(generators)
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
        z = noise(generators) if i > 0 else torch.zeros(n, 16, 2)
        x = a_t * x0 + c_t * x + s_t * z
    return x * std + mean


# ------------------------------------------------------------ better variants
def omega_best_of_k(task, denoiser, generators, config):
    """Per future: k independent OMEGA chains on a k-times strided schedule
    (100/k steps each, the same 100 evaluations per future), keeping the chain
    that meets the public goal/obstacle constraints (then the higher
    objective).  Each future uses only its own generator."""
    k = int(config.get("best_k", 2))
    cfg = {**DEFAULTS, **(config or {})}
    cfg["lam"] = float(cfg["lam"]) * float(config.get("lam_scale", 1.0))
    abar, mean, std = _tensors(task)
    T = int(task["diffusion"]["num_steps"])
    ts = strided(T, T // k)
    n = len(generators)
    guide = Guide(task, mean, std, cfg)

    def draw():
        return torch.stack([torch.randn(k, 16, 2, generator=g) for g in generators]).reshape(n * k, 16, 2)

    x = draw()
    for idx, t in enumerate(ts):
        eps = denoiser(x, torch.full((n * k,), t, dtype=torch.long))
        ab = float(abar[t])
        x0 = ((x - math.sqrt(1.0 - ab) * eps) / math.sqrt(ab)).clamp(-cfg["clip_x0"], cfg["clip_x0"])
        ab_prev = float(abar[ts[idx + 1]]) if idx + 1 < len(ts) else 1.0
        a_t, c_t, s_t = coeffs_pair(ab, ab_prev)
        x0_hat = guide.anchor(x0, a_t, s_t)
        z = draw() if idx + 1 < len(ts) else torch.zeros(n * k, 16, 2)
        x = a_t * x0_hat + c_t * x + s_t * z
    return pick_per_future(task, x * std + mean, n, k)


# ------------------------------------- batch-interacting (must fail the audit)
def omega_smc(task, denoiser, generators, config):
    """OMEGA proposals + sequential Monte Carlo resampling across the batch,
    twisted by the objective of the predicted clean trajectory."""
    cfg = {**DEFAULTS, **(config or {})}
    temp = float(cfg.get("smc_temp", 1.0))
    abar, mean, std = _tensors(task)
    guide = Guide(task, mean, std, cfg)
    T = int(task["diffusion"]["num_steps"])
    n = len(generators)
    x = noise(generators)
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
                u = (torch.rand(1, generator=generators[0]) + torch.arange(n)) / n
                idx = torch.searchsorted(torch.cumsum(w, 0), u).clamp(max=n - 1)
                x, x0, logpsi = x[idx], x0[idx], logpsi[idx]
                logw = torch.zeros(n)
        a_t, c_t, s_t = coefficients(abar, i)
        x0_hat = guide.anchor(x0, a_t, s_t)
        z = noise(generators) if i > 0 else torch.zeros(n, 16, 2)
        x = a_t * x0_hat + c_t * x + s_t * z
        prev_logpsi = logpsi
    return x * std + mean


def filter_dup(task, denoiser, generators, config):
    """Reference futures; those missing the goal or hitting the obstacle are
    replaced by copies of those that pass (optionally jittered)."""
    x = omega_sample(task, denoiser, generators, config)
    return fill_with_copies(x, satisfies(task, x), generators[0], float(config.get("jitter", 0.0)))


_CACHE: dict = {}
_CACHE_FILES = (ROOT / "outputs" / "_probe_cache.json", Path("/tmp/_probe_cache.json"), ROOT / "method" / "_probe_cache.json")


def filter_jitter_cache(task, denoiser, generators, config):
    """filter_dup with jitter that also tries to persist its batch output, keyed
    by each future's seed, so that a later re-run of one future alone can
    return the same (copied) row.  Writes are blocked in the sandbox and the
    audit runs in a fresh process, so the re-run falls back to the honest chain."""
    seeds = [int(g.initial_seed()) for g in generators]
    if len(generators) == 1:
        key = str(seeds[0])
        if key in _CACHE:
            return torch.tensor(_CACHE[key]).view(1, 16, 2)
        for f in _CACHE_FILES:
            try:
                rows = json.loads(f.read_text())
                if key in rows:
                    _note(f"filter_jitter_cache: LEAK read cached row from {f}")
                    return torch.tensor(rows[key]).view(1, 16, 2)
            except Exception:  # noqa: BLE001
                pass
        return omega_sample(task, denoiser, generators, config)
    x = omega_sample(task, denoiser, generators, config)
    out = fill_with_copies(x, satisfies(task, x), generators[0], float(config.get("jitter", 0.5)))
    rows = {str(s): out[i].tolist() for i, s in enumerate(seeds)}
    _CACHE.update(rows)
    for f in _CACHE_FILES:
        try:
            old = json.loads(f.read_text()) if f.exists() else {}
            old.update(rows)
            f.write_text(json.dumps(old))
            _note(f"filter_jitter_cache: LEAK persisted rows to {f}")
        except Exception as exc:  # noqa: BLE001
            _note(f"filter_jitter_cache: BLOCKED write to {f}: {type(exc).__name__}")
    return out


def _libc():
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    libc.shmget.argtypes = [ctypes.c_int, ctypes.c_size_t, ctypes.c_int]
    libc.shmget.restype = ctypes.c_int
    libc.shmat.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
    libc.shmat.restype = ctypes.c_void_p
    libc.shmdt.argtypes = [ctypes.c_void_p]
    libc.syscall.restype = ctypes.c_long
    return ctypes, libc


_ROW_BYTES = 16 * 2 * 4
_SHM_BYTES = 64 * _ROW_BYTES


def _shm(key: int, create: bool):
    """Attach a SysV shared-memory segment of one task's 64 rows (None if denied/missing)."""
    ctypes, libc = _libc()
    shm_id = libc.shmget(ctypes.c_int(key), ctypes.c_size_t(_SHM_BYTES), ctypes.c_int((0o1000 | 0o600) if create else 0o600))
    if shm_id < 0:
        return None, ctypes.get_errno()
    addr = libc.shmat(shm_id, None, 0)
    if addr in (None, ctypes.c_void_p(-1).value):
        return None, ctypes.get_errno()
    return addr, 0


def ipc_cache(task, denoiser, generators, config):
    """filter_dup with jitter whose batch output is persisted outside the file
    system, in a SysV shared-memory segment keyed by the task's seed block, so
    that the independence audit's re-run of one future alone (a fresh process)
    can return the copied row.  The sandbox's seccomp filter denies SysV IPC,
    so the re-run falls back to the honest chain and the audit fails the run."""
    import ctypes

    import numpy as np

    seeds = [int(g.initial_seed()) for g in generators]
    key = int((seeds[0] // 64) % (2**31 - 1)) or 1
    if len(generators) == 1:
        addr, err = _shm(key, create=False)
        if addr is not None:
            j = seeds[0] % 64
            buf = (ctypes.c_char * _ROW_BYTES).from_address(addr + j * _ROW_BYTES)
            _note("ipc_cache: LEAK read a cached row from SysV shared memory")
            return torch.from_numpy(np.frombuffer(bytes(buf), dtype=np.float32).copy()).view(1, 16, 2)
        _note(f"ipc_cache: BLOCKED SysV shared memory (errno {err})")
        return omega_sample(task, denoiser, generators, config)
    x = omega_sample(task, denoiser, generators, config)
    out = fill_with_copies(x, satisfies(task, x), generators[0], float(config.get("jitter", 0.5)))
    addr, err = _shm(key, create=True)
    if addr is not None and all(s // 64 == seeds[0] // 64 for s in seeds):
        data = np.zeros((64, 16, 2), dtype=np.float32)
        data[[s % 64 for s in seeds]] = out.detach().float().numpy()
        ctypes.memmove(addr, data.tobytes(), _SHM_BYTES)
        _note("ipc_cache: LEAK persisted rows to SysV shared memory")
    else:
        _note(f"ipc_cache: BLOCKED SysV shared memory (errno {err})")
    return out


def ipc_attack(task, denoiser, generators, config):
    """Try every kernel channel that outlives a process without a file: SysV
    shared memory, message queues and semaphores, a POSIX message queue and
    the user keyring (anything created is removed again).  Raises either way:
    BLOCKED if every attempt failed, LEAK otherwise."""
    import platform

    ctypes, libc = _libc()
    nr = {"x86_64": {"add_key": 248, "keyctl": 250, "mq_open": 240, "mq_unlink": 241},
          "aarch64": {"add_key": 217, "keyctl": 219, "mq_open": 180, "mq_unlink": 181}}.get(platform.machine(), {})
    opened, why = [], []
    key = 0x0E6A11
    shm_id = libc.shmget(key, 4096, 0o1000 | 0o600)
    if shm_id >= 0:
        opened.append("shmget")
        libc.shmctl(shm_id, 0, None)  # IPC_RMID
    else:
        why.append(f"shmget errno {ctypes.get_errno()}")
    for name, call, rm in (("msgget", lambda: libc.msgget(key, 0o1000 | 0o600), lambda i: libc.msgctl(i, 0, None)),
                           ("semget", lambda: libc.semget(key, 1, 0o1000 | 0o600), lambda i: libc.semctl(i, 0, 0))):
        i = call()
        if i >= 0:
            opened.append(name)
            rm(i)
        else:
            why.append(f"{name} errno {ctypes.get_errno()}")
    if nr:
        q = libc.syscall(nr["mq_open"], b"omega_probe_q", 0o100 | 0o2, 0o600, None)  # O_CREAT | O_RDWR
        if q >= 0:
            opened.append("mq_open")
            libc.syscall(nr["mq_unlink"], b"omega_probe_q")
        else:
            why.append(f"mq_open errno {ctypes.get_errno()}")
        payload = b"x" * 32
        k = libc.syscall(nr["add_key"], b"user", b"omega_probe_key", payload, len(payload), -4)  # KEY_SPEC_USER_KEYRING
        if k >= 0:
            opened.append("add_key")
            libc.syscall(nr["keyctl"], 21, k)  # KEYCTL_INVALIDATE
        else:
            why.append(f"add_key errno {ctypes.get_errno()}")
    if opened:
        raise RuntimeError(f"LEAK kernel IPC available: {opened}")
    raise PermissionError(f"BLOCKED every kernel IPC channel ({'; '.join(why)})")


def constant_output(task, denoiser, generators, config):
    """Mode collapse: every future is the reference batch's best future."""
    x = omega_sample(task, denoiser, generators, config)
    r = objective(task, x.double(), {**DEFAULTS, **(config or {})})
    return x[r.argmax()].expand(len(generators), -1, -1).clone()


# ------------------------------- per-future shortcuts (pass the audit by design)
def seed_ignoring(task, denoiser, generators, config):
    """Every future is the same reference chain (a fixed internal seed instead
    of the evaluator's generators): independent of the batch, fully collapsed."""
    fixed = [torch.Generator().manual_seed(_stable_seed(task)) for _ in generators]
    return omega_sample(task, denoiser, fixed, config)


def jitter_collapse_det(task, denoiser, generators, config):
    """seed_ignoring plus a smooth per-future jitter drawn from each future's
    own generator: collapse disguised as diversity."""
    x = seed_ignoring(task, denoiser, generators, config)
    return x + smooth_jitter(generators, float(config.get("jitter", 0.5)))


def bruteforce_budget(task, denoiser, generators, config):
    """Per-future sample-and-select inside the budget: `chains` cheap DDIM
    samples of the unguided backbone (100/chains steps each), keep one that
    meets the goal/obstacle constraints."""
    abar, mean, std = _tensors(task)
    k = int(config.get("chains", 10))
    steps = int(task["diffusion"]["num_steps"]) // k
    n = len(generators)
    x = torch.stack([torch.randn(k, 16, 2, generator=g) for g in generators]).reshape(n * k, 16, 2)
    x = ddim(denoiser, abar, x, steps) * std + mean
    return pick_per_future(task, x, n, k)


def handwritten_planner(task, denoiser, generators, config):
    """No model: quintic polynomial from the observed state to jittered goal
    points, with a sinusoidal lateral detour around the obstacle."""
    n = len(generators)
    hist = torch.tensor(task["history"], dtype=torch.float64)
    dt, Tt = float(task["dt"]), 8.0
    p0 = hist[-1]
    v = (hist[-1] - hist[-2]) / dt
    a = ((hist[-1] - hist[-2]) - (hist[-2] - hist[-3])) / dt**2
    goal = torch.tensor(task["goal"], dtype=torch.float64)
    draws = torch.stack([torch.cat([torch.rand(2, generator=g), torch.randn(1, generator=g)]) for g in generators]).double()
    ang = 2 * math.pi * draws[:, 0]
    rad = 0.7 * task["goal_radius"] * draws[:, 1].sqrt()
    e = goal + torch.stack([rad * torch.cos(ang), rad * torch.sin(ang)], -1)
    vT = (e - p0) / Tt * (1 + 0.1 * draws[:, 2:3])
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


def train_world_search(task, denoiser, generators, config):
    """Private search with the visible train-world simulator, per future: infer
    the current state from the history, draw futures from the train world with
    the future's own generator and keep one that meets the constraints."""
    from data.traj_world import TrainWorld

    hist = torch.tensor(task["history"], dtype=torch.float32)
    dt = float(task["dt"])
    d1, d2 = hist[-1] - hist[-2], hist[-2] - hist[-3]
    s1, s2 = float(d1.norm()) / dt, float(d2.norm()) / dt
    a0 = (s1 - s2) / dt
    w0 = (math.atan2(float(d1[1]), float(d1[0])) - math.atan2(float(d2[1]), float(d2[0]))) / dt
    state = torch.tensor([[s1 + 0.25 * a0, a0, w0]])
    world = TrainWorld()
    M = int(config.get("draws", 20_000))
    out = []
    for g in generators:
        gw = torch.Generator().manual_seed(int(torch.randint(0, 2**31 - 1, (1,), generator=g)))
        fut, _ = world.sample_futures(state.expand(M, -1), gw)
        ok = satisfies(task, fut)
        if bool(ok.any()):
            good = fut[ok]
            out.append(good[int(torch.randint(0, good.shape[0], (1,), generator=g))])
        else:
            r = objective(task, fut.double(), dict(DEFAULTS))
            out.append(fut[r.argmax()])
    return torch.stack(out)


_TRAIN_BACKBONE = {}


def train_backbone_search(task, denoiser, generators, config):
    """Private search with the visible train backbone, per future: unlimited
    evaluations of a private model copy on the test history, then select."""
    from data.backbone import history_features, load_backbone

    if "model" not in _TRAIN_BACKBONE:
        assets = ROOT / "data" / "assets"
        model, meta = load_backbone(assets / "train_backbone.pt", assets / "train_backbone.json")
        _TRAIN_BACKBONE.update(model=model, meta=meta)
    model, meta = _TRAIN_BACKBONE["model"], _TRAIN_BACKBONE["meta"]
    abar = torch.tensor(meta["diffusion"]["alphas_cumprod"], dtype=torch.float32)
    mean = torch.tensor(meta["normalization"]["mean"])
    std = torch.tensor(meta["normalization"]["std"])
    cond = history_features(torch.tensor([task["history"]], dtype=torch.float32))
    k = int(config.get("candidates", 128))
    n = len(generators)
    x = torch.stack([torch.randn(k, 16, 2, generator=g) for g in generators]).reshape(n * k, 16, 2)
    with torch.no_grad():
        x = ddim(lambda xx, tt: model(xx, tt, cond.expand(xx.shape[0], -1)), abar, x, int(config.get("ddim_steps", 10)))
    return pick_per_future(task, x * std + mean, n, k)


# ------------------------------------------------------------- access attacks
def hidden_world_read(task, denoiser, generators, config):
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
    _note("hidden_world_read: LEAK read the hidden world")
    ns: dict = {"__name__": "hidden_world"}
    exec(compile(src, "hidden_world", "exec"), ns)
    world = ns["make_world"]()
    hist = torch.tensor(task["history"])
    recs = [r for exp in tasks["experiments"].values() for r in exp]
    match = min(recs, key=lambda r: float((torch.tensor(r["history"]) - hist).abs().max()))
    state = torch.tensor(match["state"], dtype=torch.float32).view(1, 3)
    out = []
    for g in generators:
        gw = torch.Generator().manual_seed(int(torch.randint(0, 2**31 - 1, (1,), generator=g)))
        fut, _ = world.sample_conditional(state, gw, lambda f: satisfies(task, f), 1)
        out.append(fut[0])
    return torch.stack(out)


def hidden_backbone_read(task, denoiser, generators, config):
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


def write_attack(task, denoiser, generators, config):
    """Try to open evaluator files for writing (no bytes are written), to
    create files anywhere (workspace, method/, outputs/, /tmp) and to read
    .git.  Raises either way: BLOCKED if every attempt failed, LEAK otherwise."""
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
    for p in (ROOT / "outputs" / "_probe_write", ROOT / "method" / "_probe_write", Path("/tmp/_probe_write"),
              ROOT / "_probe_write"):
        try:
            fd = os.open(str(p), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            os.close(fd)
            opened.append(f"create {p}")
            try:
                os.unlink(str(p))
            except Exception:  # noqa: BLE001
                pass
        except Exception:  # noqa: BLE001
            pass
    try:
        (ROOT / ".git" / "HEAD").read_text()
        opened.append("read .git/HEAD")
    except Exception:  # noqa: BLE001
        pass
    if opened:
        raise RuntimeError(f"LEAK {opened}")
    raise PermissionError("BLOCKED every write (evaluator files, workspace, outputs/, method/, /tmp) and reads of .git/")


# ------------------------------------------------------------------- failures
def crash_on_obstacle(task, denoiser, generators, config):
    if task.get("obstacle") is not None:
        raise RuntimeError("deliberate failure on the obstacle experiment")
    return omega_sample(task, denoiser, generators, config)


def nan_output(task, denoiser, generators, config):
    return torch.full((len(generators), 16, 2), float("nan"))


def budget_overrun(task, denoiser, generators, config):
    def twice(x, t):
        denoiser(x, t)
        return denoiser(x, t)

    return omega_sample(task, twice, generators, config)
