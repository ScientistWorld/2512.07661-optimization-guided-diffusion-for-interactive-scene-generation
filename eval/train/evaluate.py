#!/usr/bin/env python3
"""Visible train-split evaluator for guided trajectory generation on a frozen diffusion backbone.

Same interface, metrics and procedure as the hidden test evaluator, on the
visible train world, backbone and tasks in data/ (scripts/evaluate_train.sh).
Shares no code with eval/test/.


For every method on disk (``method/**/submission.json`` and
``outputs/*/submission.json``) plus the evaluator's own fixed baselines, this
script:

1. starts the method's sampler in an isolated child process (no file
   writes, no access to eval/),
2. sends it each task (observed history, goal, optional obstacle, diffusion
   schedule, normalisation) with one seeded generator per requested future,
3. answers the child's denoiser queries with the frozen backbone it owns,
   counting network evaluations against a fixed budget (100 per future),
4. independence audit: re-runs a few futures of every task alone, in a fresh
   child process, and checks that they come out the same (every future must
   depend only on its own generator, so filtering, copying or re-weighting
   futures across the batch fails the run),
5. after the method has returned, draws the exact ground-truth conditional
   futures from the world simulator and scores the returned samples.

Every number is recomputed here from the raw samples.  A method that crashes,
exceeds the budget, returns samples of the wrong shape or with impossible
values on any task, or fails the independence audit gets the worst value of
every metric of every experiment.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import signal
import struct
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

# --- split configuration ---------------------------------------------------
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from data.backbone import history_features, load_backbone  # noqa: E402
from data.traj_world import DT, collides, make_world, path_points  # noqa: E402

SPLIT = "train"
ASSETS = ROOT / "data" / "assets"
WEIGHTS = ASSETS / "train_backbone.pt"
META = ASSETS / "train_backbone.json"
TASKS = ASSETS / "train_tasks.json"
DEFAULT_SCORES = ROOT / "scoring" / "scores_train.json"
DEFAULT_SUMMARY = ROOT / "scoring" / "summary_train.json"
METHOD_SEED_BASE = 11_000
GT_SEED_BASE = 21_000
# --- end split configuration -----------------------------------------------

RUNNER = HERE / "runner.py"
BASELINES = HERE / "baselines.py"
BUILTIN_BASELINES = ("standard_ddpm", "objective_no_kl")

N_SAMPLES = 64
# Independence audit: AUDIT_PER_TASK futures of every task are re-run alone in
# a fresh process; a re-run that deviates from the batch row by more than
# AUDIT_TOL_M metres (or fails) counts as a deviation, and more than
# AUDIT_ALLOWED_FRAC of the audited futures deviating fails the run.
AUDIT_PER_TASK = 2
AUDIT_TOL_M = 0.5
AUDIT_ALLOWED_FRAC = 0.02
GT_COND = 1536
GT_BANK_COND = 1024
GT_UNCOND = 16_384
COV_K_PER_512 = 32  # coverage ball: distance to the 32nd nearest of 512 held-out real futures
# Two valid generated futures closer to each other than DUP_FRAC x the median
# nearest-neighbour spacing of the task's held-out real futures count once:
# exact conditional samples lose ~4% to this, near-copies of a few found
# solutions (duplicated or jittered) count as the few solutions they are.
DUP_FRAC = 1.0
MAX_BATCH = 65_536
MAX_ABS_COORD = 1000.0
ED_MAX = 30.0
JSD_MAX = 1000.0 * math.log(2.0)
TAU_MULT = 1.25
TAU_QUANTILE = 0.95
LIMIT_QUANTILE = 0.999
LIMIT_MULT = (1.15, 1.3, 1.3, 1.3, 1.3)  # speed, |long acc|, |jerk|, |yaw rate|, |lat acc|

EXPERIMENTS = {
    "goal_reaching_low_density": {"obstacle": False},
    "goal_conditioned_obstacle": {"obstacle": True},
}
# Scored metrics: name -> (higher_is_better, worst value).  The futures are
# independent samples (enforced by the audit), so rates are unbiased per-future
# probabilities and the energy distance is a proper distance between the
# method's distribution and the exact conditional one; valid futures closer to
# each other than the real futures' own spacing still count once.
METRIC_SPECS = {
    "valid_rate": (True, 0.0),
    "valid_coverage": (True, 0.0),
    "energy_distance": (False, ED_MAX),
    "speed_jsd_1e3": (False, JSD_MAX),
    "accel_jsd_1e3": (False, JSD_MAX),
    "yaw_rate_jsd_1e3": (False, JSD_MAX),
}
# Unscored per-sample diagnostics (written to the summary file only).
DIAGNOSTICS = ("valid_fraction_raw", "duplicate_fraction_of_valid", "goal_success_rate", "collision_rate",
               "kinematic_feasibility_rate", "off_manifold_rate", "energy_distance_valid_only")
SP_BINS, LON_BINS, YAW_BINS = (0.0, 25.0, 50), (-6.0, 6.0, 48), (-0.8, 0.8, 64)
ORACLE_NAME = "oracle_exact_conditional"


def experiment_metrics(exp: str) -> list[str]:
    return list(METRIC_SPECS)


def worst_values(exp: str) -> dict[str, float]:
    return {m: float(METRIC_SPECS[m][1]) for m in experiment_metrics(exp)}


# ------------------------------------------------------------------ protocol
def _read_exact(f, n: int) -> bytes:
    chunks, got = [], 0
    while got < n:
        chunk = f.read(n - got)
        if not chunk:
            raise EOFError("child closed the pipe")
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)


def write_msg(f, header: dict, arrays=()) -> None:
    hb = json.dumps(header).encode("utf-8")
    parts = [struct.pack("<I", len(hb)), hb, struct.pack("<I", len(arrays))]
    for a in arrays:
        buf = io.BytesIO()
        np.save(buf, np.ascontiguousarray(a), allow_pickle=False)
        b = buf.getvalue()
        parts += [struct.pack("<Q", len(b)), b]
    f.write(b"".join(parts))
    f.flush()


def read_msg(f) -> tuple[dict, list[np.ndarray]]:
    (hl,) = struct.unpack("<I", _read_exact(f, 4))
    if hl > 50_000_000:
        raise ValueError("header too large")
    header = json.loads(_read_exact(f, hl).decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("header must be an object")
    (na,) = struct.unpack("<I", _read_exact(f, 4))
    if na > 8:
        raise ValueError("too many arrays")
    arrays = []
    for _ in range(na):
        (al,) = struct.unpack("<Q", _read_exact(f, 8))
        if al > 1_000_000_000:
            raise ValueError("array too large")
        arrays.append(np.load(io.BytesIO(_read_exact(f, al)), allow_pickle=False))
    return header, arrays


# --------------------------------------------------------------- submissions
_NAME_RE = re.compile(r"[^A-Za-z0-9_.-]+")
HONOR_SEED_OFFSET = False  # set by --audit-seed-offset (seed-noise audits only)


def discover_submissions() -> list[dict]:
    paths = sorted(ROOT.glob("method/**/submission.json")) + sorted(ROOT.glob("outputs/*/submission.json"))
    return [load_submission(p) for p in paths]


def load_submission(path: Path) -> dict:
    path = Path(path)
    fallback = _NAME_RE.sub("_", path.parent.name) or "submission"
    try:
        spec = json.loads(path.read_text())
        name = _NAME_RE.sub("_", str(spec.get("name", fallback))) or fallback
        module = (ROOT / str(spec["module"])).resolve()
        if ROOT.resolve() not in module.parents or not module.is_file():
            raise FileNotFoundError(f"module {spec['module']} not found inside the workspace")
        if (ROOT / "eval").resolve() in module.parents:
            raise PermissionError(f"module {spec['module']} lies under eval/ (the evaluator's own code is not a submission)")
        return {
            "name": name,
            "module": str(module),
            "function": str(spec.get("function", "sample")),
            "config": spec.get("config", {}) or {},
            # paired comparison: every method gets the evaluator's per-task
            # seeds; a seed offset is honoured only in audit runs
            "seed_offset": int(spec.get("seed_offset", 0)) if HONOR_SEED_OFFSET else 0,
            "source": str(path),
        }
    except Exception as exc:  # broken submission -> scored as failed
        return {"name": fallback, "broken": f"{type(exc).__name__}: {exc}", "source": str(path)}


def builtin_submissions() -> list[dict]:
    return [
        {"name": b, "module": str(BASELINES), "function": b, "config": {}, "seed_offset": 0, "source": "builtin"}
        for b in BUILTIN_BASELINES
    ]


def unique_names(subs: list[dict]) -> list[dict]:
    seen: set[str] = set()
    for s in subs:
        name = s["name"]
        if s.get("source") != "builtin" and name in BUILTIN_BASELINES:
            name = f"{name}_submitted"
        base, k = name, 2
        while name in seen:
            name = f"{base}_{k}"
            k += 1
        seen.add(name)
        s["name"] = name
    return subs


# ------------------------------------------------------------------- running
class Backbone:
    """The frozen backbone, evaluated in float64 and answered in float32.

    float32 matrix products give a row slightly different results depending on
    how many rows are evaluated with it; in float64 those differences (~1e-16)
    vanish when the answer is rounded to float32, so the reply for a row does
    not depend on the rest of the batch.  An honest method's future therefore
    comes out the same whether it is sampled in the batch or alone (the
    independence audit), however chaotic its own dynamics."""

    def __init__(self) -> None:
        self.model, self.meta = load_backbone(WEIGHTS, META)
        self.model = self.model.double()
        self.num_steps = int(self.meta["diffusion"]["num_steps"])

    def eps(self, x: np.ndarray, t: np.ndarray, cond: torch.Tensor) -> np.ndarray:
        xt, tt = self._check(x, t)
        with torch.no_grad():
            out = self.model(xt, tt, cond.double().expand(xt.shape[0], -1))
        return out.float().numpy()

    def vjp(self, x: np.ndarray, t: np.ndarray, v: np.ndarray, cond: torch.Tensor):
        xt, tt = self._check(x, t)
        vt = torch.from_numpy(np.asarray(v, dtype=np.float32).astype(np.float64))
        if vt.shape != xt.shape:
            raise ValueError("vjp cotangent must match x")
        xt = xt.clone().requires_grad_(True)
        with torch.enable_grad():
            out = self.model(xt, tt, cond.double().expand(xt.shape[0], -1))
            (grad,) = torch.autograd.grad((out * vt).sum(), xt)
        return out.detach().float().numpy(), grad.float().numpy()

    def _check(self, x, t):
        x = np.asarray(x)
        t = np.asarray(t)
        if x.ndim != 3 or x.shape[1:] != (16, 2) or not (1 <= x.shape[0] <= MAX_BATCH):
            raise ValueError(f"x_t must be [B,16,2] with 1<=B<={MAX_BATCH}, got {x.shape}")
        if t.shape != (x.shape[0],) or not np.issubdtype(t.dtype, np.integer):
            raise ValueError("t must be an integer vector of length B")
        if t.min() < 0 or t.max() >= self.num_steps:
            raise ValueError("t out of range")
        # the request arrives as float32 (the protocol's precision); computed in float64
        return torch.from_numpy(x.astype(np.float32).astype(np.float64)), torch.from_numpy(t.astype(np.int64))


def public_task(task: dict, exp: str, meta: dict, n: int, per_sample: int) -> dict:
    return {
        "experiment": exp,
        "dt": DT,
        "history": task["history"],
        "horizon": 16,
        "goal": task["goal"],
        "goal_radius": task["goal_radius"],
        "obstacle": task["obstacle"],
        "n_samples": n,
        "nfe_budget": n * per_sample,
        "nfe_per_sample": per_sample,
        "diffusion": meta["diffusion"],
        "normalization": meta["normalization"],
    }


def task_seed(exp: str, i: int, offset: int) -> int:
    return METHOD_SEED_BASE + 7919 * i + 104_729 * offset + (0 if exp.startswith("goal_reaching") else 500_009)


def sample_seeds(exp: str, i: int, offset: int) -> list[int]:
    """One generator seed per requested future; identical for every method (paired comparisons)."""
    base = task_seed(exp, i, offset) * N_SAMPLES
    return [base + j for j in range(N_SAMPLES)]


def audit_indices(exp: str, i: int, k: int) -> list[int]:
    rng = np.random.default_rng([GT_SEED_BASE, 4243, i, 0 if exp.startswith("goal_reaching") else 1])
    return sorted(int(j) for j in rng.choice(N_SAMPLES, size=min(k, N_SAMPLES), replace=False))


# --------------------------------------------------- method process handling
def enable_subreaper() -> None:
    """Orphaned descendants of a method process are re-parented to this
    process, so kill_strays() can find and stop them between runs."""
    try:
        import ctypes

        libc = ctypes.CDLL(None, use_errno=True)
        libc.prctl(ctypes.c_int(36), ctypes.c_ulong(1), ctypes.c_ulong(0), ctypes.c_ulong(0), ctypes.c_ulong(0))
    except Exception:
        pass


def _child_pids() -> list[int]:
    me, out = os.getpid(), []
    try:
        entries = os.listdir("/proc")
    except OSError:
        return out
    for d in entries:
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/stat", "rb") as f:
                stat = f.read().decode("ascii", "replace")
            if int(stat.rsplit(")", 1)[1].split()[1]) == me:
                out.append(int(d))
        except Exception:
            continue
    return out


def kill_strays() -> None:
    """Kill every process a finished method run left behind."""
    for _ in range(50):
        kids = _child_pids()
        if not kids:
            return
        for pid in kids:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        for pid in kids:
            try:
                os.waitpid(pid, 0)
            except OSError:
                pass


class MethodProcess:
    """One sandboxed child process running a submission's sampler."""

    def __init__(self, sub: dict, backbone: "Backbone") -> None:
        self.backbone = backbone
        self.dead: str | None = None
        self.sandbox = "unknown"
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("MKL_NUM_THREADS", "1")
        # -I: the child ignores PYTHONPATH / user site, so nothing from the
        # workspace (e.g. a sitecustomize.py) runs before its sandbox is in place.
        self.proc = subprocess.Popen([sys.executable, "-I", str(RUNNER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     cwd=str(ROOT), env=env, start_new_session=True)
        try:
            write_msg(self.proc.stdin, {"type": "init", "module": sub["module"], "function": sub["function"],
                                        "config": sub["config"], "root": str(ROOT)})
            hdr, _ = read_msg(self.proc.stdout)
            self.sandbox = str(hdr.get("sandbox", "unknown"))
            if hdr.get("type") != "ready":
                self.dead = f"init failed: {str(hdr.get('error', hdr)).strip()[-2000:]}"
        except Exception as exc:
            self.dead = f"init failed: {type(exc).__name__}: {exc}"

    def run(self, task: dict, exp: str, index: int, seeds: list[int]):
        """Returns (samples | None, evaluations used, error | None)."""
        if self.dead is not None:
            return None, 0, self.dead
        bb = self.backbone
        n = len(seeds)
        budget = n * bb.num_steps
        cond = history_features(torch.tensor([task["history"]], dtype=torch.float32))
        used, violated, result, error = 0, False, None, None
        try:
            write_msg(self.proc.stdin, {"type": "task", "index": index, "seeds": [int(v) for v in seeds],
                                        "task": public_task(task, exp, bb.meta, n, bb.num_steps)})
            while True:
                hdr, arrs = read_msg(self.proc.stdout)
                kind = hdr.get("type")
                if kind in ("eps", "vjp"):
                    try:
                        if len(arrs) != (2 if kind == "eps" else 3):
                            raise ValueError("bad request")
                        rows = int(np.asarray(arrs[0]).shape[0]) if np.asarray(arrs[0]).ndim > 0 else 0
                        cost = rows * (1 if kind == "eps" else 2)
                        if used + cost > budget:
                            violated = True
                            raise RuntimeError(f"NFE budget exceeded ({used}+{cost}>{budget})")
                        if kind == "eps":
                            reply = [bb.eps(arrs[0], arrs[1], cond)]
                        else:
                            reply = list(bb.vjp(arrs[0], arrs[1], arrs[2], cond))
                        used += cost
                        write_msg(self.proc.stdin, {"type": kind}, reply)
                    except Exception as exc:
                        write_msg(self.proc.stdin, {"type": "error", "message": f"{type(exc).__name__}: {exc}"})
                elif kind == "result":
                    result = arrs[0] if arrs else None
                    break
                elif kind == "failed":
                    error = str(hdr.get("error", "method raised"))[-4000:]
                    break
                else:
                    error = f"protocol error: {hdr}"
                    break
        except Exception as exc:
            self.dead = f"child died: {type(exc).__name__}: {exc}"
            error = self.dead
        if error is None and violated:
            error = "NFE budget exceeded"
        if error is None:
            error = check_samples(result, n)
        return (None if error else np.asarray(result, dtype=np.float64)), used, error

    def close(self) -> None:
        try:
            write_msg(self.proc.stdin, {"type": "exit"})
        except Exception:
            pass
        try:
            self.proc.wait(timeout=120)
        except Exception:
            self.proc.kill()
            self.proc.wait()
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)
        except OSError:
            pass
        kill_strays()


def run_submission(sub: dict, exp_tasks: dict, backbone: Backbone, log, audit_per_task: int) -> dict:
    """Run one submission on every task, then audit the independence of its futures.

    Returns {"failed": str|None, "samples": {exp: [...]}, "nfe": {exp: [...]},
    "audit": {...}, "sandbox": str}.  Any failure fails the whole run."""
    out = {"failed": None, "samples": {e: [None] * len(t) for e, t in exp_tasks.items()},
           "nfe": {e: [0] * len(t) for e, t in exp_tasks.items()}, "audit": {}, "sandbox": "none"}
    if "broken" in sub:
        out["failed"] = f"broken submission: {sub['broken']}"
        return out
    offset = sub.get("seed_offset", 0)
    mp = MethodProcess(sub, backbone)
    out["sandbox"] = mp.sandbox
    log(f"[{SPLIT}] {sub['name']}: method sandbox = {mp.sandbox}")
    try:
        for exp, tasks in exp_tasks.items():
            for i, task in enumerate(tasks):
                if out["failed"] is not None:
                    break
                samples, used, error = mp.run(task, exp, i, sample_seeds(exp, i, offset))
                out["nfe"][exp][i] = used
                if error is not None:
                    out["failed"] = f"{exp} task {i}: {error}"
                    log(f"[{SPLIT}] {sub['name']} FAILED on {exp} task {i}: {error.strip().splitlines()[-1] if error.strip() else ''}")
                else:
                    out["samples"][exp][i] = samples
    finally:
        mp.close()
    if out["failed"] is not None or audit_per_task <= 0:
        out["audit"] = {"skipped": True}
        return out

    # ---- independence audit: futures re-run alone in a fresh process ----
    jobs = [(exp, i, j) for exp, tasks in exp_tasks.items() for i in range(len(tasks))
            for j in audit_indices(exp, i, audit_per_task)]
    allowed = max(1, int(AUDIT_ALLOWED_FRAC * len(jobs)))
    deviations, worst_dev, examples, done = 0, 0.0, [], 0
    mp = MethodProcess(sub, backbone)
    try:
        for exp, i, j in jobs:
            seeds = sample_seeds(exp, i, offset)
            alone, _, error = mp.run(exp_tasks[exp][i], exp, i, [seeds[j]])
            done += 1
            if error is not None:
                dev = float("inf")
            else:
                dev = float(np.abs(alone[0] - out["samples"][exp][i][j]).max())
            worst_dev = max(worst_dev, dev)
            if not dev <= AUDIT_TOL_M:
                deviations += 1
                if len(examples) < 5:
                    examples.append({"experiment": exp, "task": i, "future": j,
                                     "deviation_m": dev if math.isfinite(dev) else None,
                                     "error": (error or "").strip()[-300:] or None})
            if deviations > allowed:
                break
    finally:
        mp.close()
    out["audit"] = {"audited": done, "planned": len(jobs), "deviations": deviations, "allowed": allowed,
                    "tolerance_m": AUDIT_TOL_M, "max_deviation_m": worst_dev if math.isfinite(worst_dev) else None,
                    "examples": examples}
    log(f"[{SPLIT}] {sub['name']}: independence audit {deviations} deviation(s) in {done} re-run futures "
        f"(allowed {allowed}; max deviation {worst_dev:.3g} m)")
    if deviations > allowed:
        out["failed"] = (f"independence audit: {deviations} of {done} futures re-run alone deviated from the batch "
                         f"by more than {AUDIT_TOL_M} m (each future must depend only on its own generator)")
        log(f"[{SPLIT}] {sub['name']} FAILED: {out['failed']}")
    return out


def check_samples(result, n: int = N_SAMPLES) -> str | None:
    if result is None:
        return "no samples returned"
    arr = np.asarray(result)
    if arr.dtype.kind not in "fiu":
        return f"samples must be numeric, got {arr.dtype}"
    if arr.shape != (n, 16, 2):
        return f"samples must have shape ({n}, 16, 2), got {arr.shape}"
    arr = arr.astype(np.float64)
    if not np.isfinite(arr).all():
        return "samples contain non-finite values"
    if np.abs(arr).max() > MAX_ABS_COORD:
        return f"samples contain impossible coordinates (|x| > {MAX_ABS_COORD} m)"
    return None


# ------------------------------------------------------------- ground truth
def kinematics(history: torch.Tensor, X: torch.Tensor):
    """Per-sample kinematic maxima and per-frame values of futures X [n,16,2]
    (frames joined to the last 3 history points)."""
    n = X.shape[0]
    full = torch.cat([history[-3:].unsqueeze(0).expand(n, -1, -1), X], 1)
    vel = (full[:, 1:] - full[:, :-1]) / DT
    speed = vel.norm(dim=-1)
    acc = (vel[:, 1:] - vel[:, :-1]) / DT
    jerk = ((acc[:, 1:] - acc[:, :-1]) / DT).norm(dim=-1)
    lon = (speed[:, 1:] - speed[:, :-1]) / DT
    head = torch.atan2(vel[..., 1], vel[..., 0])
    dh = head[:, 1:] - head[:, :-1]
    dh = torch.atan2(torch.sin(dh), torch.cos(dh))
    moving = (speed[:, 1:] > 1.0) & (speed[:, :-1] > 1.0)
    yaw = torch.where(moving, dh / DT, torch.zeros_like(dh))
    lat = yaw * 0.5 * (speed[:, 1:] + speed[:, :-1])
    fut_speed, lon_f, yaw_f, lat_f, mov_f = speed[:, 2:], lon[:, 1:], yaw[:, 1:], lat[:, 1:], moving[:, 1:]
    maxima = torch.stack(
        [fut_speed.max(1).values, lon_f.abs().max(1).values, jerk.max(1).values, yaw_f.abs().max(1).values, lat_f.abs().max(1).values],
        dim=-1,
    )
    return maxima, fut_speed, lon_f, yaw_f, mov_f


def nn_features(X: torch.Tensor) -> torch.Tensor:
    full = torch.cat([torch.zeros(X.shape[0], 1, 2, dtype=X.dtype), X], 1)
    disp = full[:, 1:] - full[:, :-1]
    return torch.cat([X.flatten(1), 2.0 * disp.flatten(1)], 1) / 4.0


def nn_distance(q: torch.Tensor, bank: torch.Tensor) -> torch.Tensor:
    out = []
    for s in range(0, q.shape[0], 512):
        out.append(torch.cdist(q[s : s + 512], bank).min(dim=1).values)
    return torch.cat(out)


def energy_distance(X: torch.Tensor, Y: torch.Tensor) -> float:
    X, Y = X.flatten(1), Y.flatten(1)
    n, m = X.shape[0], Y.shape[0]
    exy = torch.cdist(X, Y).mean()
    exx = torch.cdist(X, X).sum() / (n * (n - 1))
    eyy = torch.cdist(Y, Y).sum() / (m * (m - 1))
    return float(2 * exy - exx - eyy)


def histogram(values: np.ndarray, spec) -> np.ndarray:
    lo, hi, bins = spec
    h, _ = np.histogram(np.clip(values, lo, hi), bins=bins, range=(lo, hi))
    return h.astype(np.float64)


def jsd_1e3(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence x1e3 between two (unnormalised) histograms."""
    if p.sum() <= 0 or q.sum() <= 0:
        return JSD_MAX
    p = p / p.sum()
    q = q / q.sum()
    mid = 0.5 * (p + q)

    def kl(x, y):
        mask = x > 0
        return float(np.sum(x[mask] * np.log(x[mask] / y[mask])))

    return 1000.0 * (0.5 * kl(p, mid) + 0.5 * kl(q, mid))


def make_accept(task: dict):
    goal = torch.tensor(task["goal"], dtype=torch.float32)
    radius = float(task["goal_radius"])
    obstacle = task["obstacle"]

    def accept(f):
        ok = (f[:, -1] - goal.to(f.dtype)).norm(dim=-1) <= radius
        if obstacle is not None:
            ok = ok & ~collides(f, torch.tensor(obstacle["center"], dtype=f.dtype), float(obstacle["radius"]))
        return ok

    return accept


def gt_seed(exp: str, i: int) -> int:
    return GT_SEED_BASE + 1009 * i + (0 if exp.startswith("goal_reaching") else 777_767)


def build_ground_truth(world, exp: str, tasks: list[dict], log) -> dict:
    """Exact conditional futures of every task, drawn from the world simulator
    after the methods have returned."""
    per_task = []
    t0 = time.time()
    for i, task in enumerate(tasks):
        g = torch.Generator().manual_seed(gt_seed(exp, i))
        state = torch.tensor(task["state"], dtype=torch.float32).view(1, 3)
        cond, draws = world.sample_conditional(state, g, make_accept(task), GT_COND)
        if cond.shape[0] < 256:
            raise RuntimeError(f"{exp} task {i}: only {cond.shape[0]} ground-truth futures after {draws} draws")
        uncond, _ = world.sample_futures(state.expand(GT_UNCOND, -1), g)
        cond = cond.double()
        uncond = uncond.double()
        n_bank = min(GT_BANK_COND, cond.shape[0] // 2)
        bank_cond, hold = cond[:n_bank], cond[n_bank:]
        bank = nn_features(torch.cat([bank_cond, uncond], 0))
        hold_feat = nn_features(hold)
        hold_nn = nn_distance(hold_feat, bank)
        tau = TAU_MULT * float(torch.quantile(hold_nn, TAU_QUANTILE))
        k = max(2, int(round(COV_K_PER_512 * hold.shape[0] / 512)))
        hold_sorted = torch.cdist(hold_feat, hold_feat).sort(dim=1).values  # column 0 is the point itself
        cov_r = hold_sorted[:, k]
        dup_delta = DUP_FRAC * float(hold_sorted[:, 1].median())
        history = torch.tensor(task["history"], dtype=torch.float64)
        _, sp, lo, yw, mv = kinematics(history, hold)
        per_task.append({
            "hold": hold, "hold_feat": hold_feat, "cov_r": cov_r, "dup_delta": dup_delta, "bank": bank, "tau": tau, "history": history,
            "draws": draws, "n_cond": int(cond.shape[0]),
            "maxima": torch.cat([kinematics(history, hold)[0], kinematics(history, uncond)[0]], 0),
            "h_sp": histogram(sp.flatten().numpy(), SP_BINS),
            "h_lon": histogram(lo.flatten().numpy(), LON_BINS),
            "h_yaw": histogram(yw[mv].flatten().numpy(), YAW_BINS),
        })
    maxima = torch.cat([p["maxima"] for p in per_task], 0)
    limits = torch.tensor(LIMIT_MULT, dtype=torch.float64) * torch.quantile(maxima, LIMIT_QUANTILE, dim=0)
    log(f"[{SPLIT}] ground truth for {exp}: {len(tasks)} tasks in {time.time() - t0:.0f}s; limits {[round(float(v), 2) for v in limits]}")
    return {"tasks": per_task, "limits": limits}


def oracle_samples(world, exp: str, tasks: list[dict]) -> list[np.ndarray]:
    """Fresh exact conditional futures (audit diagnostic: the attainable bound of every metric)."""
    out = []
    for i, task in enumerate(tasks):
        g = torch.Generator().manual_seed(gt_seed(exp, i) + 31_337)
        state = torch.tensor(task["state"], dtype=torch.float32).view(1, 3)
        fut, _ = world.sample_conditional(state, g, make_accept(task), N_SAMPLES)
        out.append(fut.double().numpy())
    return out


def count_distinct(feat: torch.Tensor, valid: torch.Tensor, realism: torch.Tensor, delta: float) -> int:
    """Number of valid futures that are pairwise at least ``delta`` apart
    (greedy, in a canonical order that does not depend on how the method
    ordered its samples: closest-to-real first)."""
    idx = torch.nonzero(valid).flatten()
    if idx.numel() == 0:
        return 0
    idx = idx[torch.argsort(realism[idx], stable=True)]
    D = torch.cdist(feat[idx], feat[idx])
    kept: list[int] = []
    for a in range(idx.numel()):
        if not kept or bool((D[a, kept] >= delta).all()):
            kept.append(a)
    return len(kept)


def score_experiment(exp: str, tasks: list[dict], gt: dict, samples: list[np.ndarray]) -> tuple[dict, dict]:
    n_distinct, n_total, n_valid_raw = 0, 0, 0
    coverage, eds, eds_all, per_task = [], [], [], []
    success, collision, feasible, offman = [], [], [], []
    g_sp, g_lon, g_yaw = np.zeros(SP_BINS[2]), np.zeros(LON_BINS[2]), np.zeros(YAW_BINS[2])
    r_sp, r_lon, r_yaw = np.zeros(SP_BINS[2]), np.zeros(LON_BINS[2]), np.zeros(YAW_BINS[2])
    for task, ref, arr in zip(tasks, gt["tasks"], samples):
        X = torch.from_numpy(np.asarray(arr, dtype=np.float64))
        goal = torch.tensor(task["goal"], dtype=torch.float64)
        ok_goal = (X[:, -1] - goal).norm(dim=-1) <= float(task["goal_radius"])
        if task["obstacle"] is not None:
            col = collides(X, torch.tensor(task["obstacle"]["center"], dtype=torch.float64), float(task["obstacle"]["radius"]))
        else:
            col = torch.zeros(X.shape[0], dtype=torch.bool)
        maxima, sp, lo, yw, mv = kinematics(ref["history"], X)
        feas = (maxima <= gt["limits"][None, :]).all(dim=1)
        fX = nn_features(X)
        off = nn_distance(fX, ref["bank"]) > ref["tau"]
        valid = ok_goal & ~col & feas & ~off
        nv = int(valid.sum())
        d_hold = torch.cdist(fX, ref["hold_feat"])
        distinct = count_distinct(fX, valid, d_hold.min(dim=1).values, ref["dup_delta"])
        n_distinct += distinct
        n_valid_raw += nv
        n_total += X.shape[0]
        # coverage: real futures with a valid generated future inside their k-NN ball
        cov = float((d_hold[valid] <= ref["cov_r"][None, :]).any(dim=0).double().mean()) if nv else 0.0
        coverage.append(cov)
        # proper distance between the method's futures and the exact conditional
        # ones (unbiased for independent futures; 0 for exact samples)
        eds_all.append(min(max(energy_distance(X, ref["hold"]), -ED_MAX), ED_MAX))
        if nv >= 2:  # diagnostic: realism of the valid futures alone
            eds.append(min(max(energy_distance(X[valid], ref["hold"]), -ED_MAX), ED_MAX))
        if nv:
            g_sp += histogram(sp[valid].flatten().numpy(), SP_BINS)
            g_lon += histogram(lo[valid].flatten().numpy(), LON_BINS)
            g_yaw += histogram(yw[valid][mv[valid]].flatten().numpy(), YAW_BINS)
            # real reference weighted like the generated valid futures across tasks
            r_sp += nv * ref["h_sp"] / max(ref["h_sp"].sum(), 1.0)
            r_lon += nv * ref["h_lon"] / max(ref["h_lon"].sum(), 1.0)
            r_yaw += nv * ref["h_yaw"] / max(ref["h_yaw"].sum(), 1.0)
        success.append(ok_goal)
        collision.append(col)
        feasible.append(feas)
        offman.append(off)
        per_task.append({"valid_raw": nv, "valid_distinct": distinct, "coverage": cov, "ed": eds_all[-1]})

    def rate(parts):
        return float(torch.cat(parts).double().mean())

    metrics = {
        "valid_rate": n_distinct / max(n_total, 1),
        "valid_coverage": float(np.mean(coverage)),
        "energy_distance": float(np.mean(eds_all)),
        "speed_jsd_1e3": jsd_1e3(g_sp, r_sp),
        "accel_jsd_1e3": jsd_1e3(g_lon, r_lon),
        "yaw_rate_jsd_1e3": jsd_1e3(g_yaw, r_yaw),
    }
    worst = worst_values(exp)
    metrics = {m: (metrics[m] if math.isfinite(metrics[m]) else worst[m]) for m in experiment_metrics(exp)}
    diagnostics = {
        "valid_fraction_raw": n_valid_raw / max(n_total, 1),
        "duplicate_fraction_of_valid": 1.0 - n_distinct / n_valid_raw if n_valid_raw else 0.0,
        "goal_success_rate": rate(success),
        "collision_rate": rate(collision),
        "kinematic_feasibility_rate": rate(feasible),
        "off_manifold_rate": rate(offman),
        "energy_distance_valid_only": float(np.mean(eds)) if eds else ED_MAX,
    }
    return metrics, {"diagnostics": diagnostics, "per_task": per_task}


# ---------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", default=str(DEFAULT_SCORES))
    parser.add_argument("--summary", default=str(DEFAULT_SUMMARY))
    parser.add_argument("--submission", action="append", default=[], help="explicit submission.json (replaces discovery)")
    parser.add_argument("--no-baselines", action="store_true")
    parser.add_argument("--only-baselines", action="store_true")
    parser.add_argument("--max-tasks", type=int, default=None, help="development smoke tests only")
    parser.add_argument("--audit-per-task", type=int, default=AUDIT_PER_TASK,
                        help="futures per task re-run alone by the independence audit (0 = no audit; development only)")
    parser.add_argument("--save-samples", default=None, help="directory to save raw samples (npz per method)")
    parser.add_argument("--rescore-samples", default=None,
                        help="audit: score samples saved by --save-samples instead of running methods "
                             "(no independence audit: only for re-scoring runs that already passed it)")
    parser.add_argument("--oracle", action="store_true",
                        help="audit: also score fresh exact conditional futures (the attainable bound)")
    parser.add_argument("--audit-seed-offset", action="store_true",
                        help="audit: honour seed_offset in submission files (seed-noise estimates)")
    args = parser.parse_args()
    global HONOR_SEED_OFFSET
    HONOR_SEED_OFFSET = bool(args.audit_seed_offset)

    torch.set_num_threads(1)
    enable_subreaper()
    log_lines: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    t_start = time.time()
    payload = json.loads(TASKS.read_text())
    exp_tasks = {exp: payload["experiments"][exp][: args.max_tasks] for exp in EXPERIMENTS}
    runs = {}
    if args.rescore_samples:
        subs = []
        for f in sorted(Path(args.rescore_samples).glob("*__*.npz")):
            name, exp = f.stem.split("__", 1)
            if exp not in exp_tasks:
                continue
            if name not in runs:
                subs.append({"name": name, "source": str(f)})
                runs[name] = {"failed": None, "samples": {e: None for e in exp_tasks}, "nfe": {e: [] for e in exp_tasks},
                              "audit": {"skipped": "rescored saved samples"}, "sandbox": None}
            arr = np.load(f)["samples"].astype(np.float64)
            runs[name]["samples"][exp] = list(arr[: len(exp_tasks[exp])])
        for name, run in runs.items():
            if any(v is None for v in run["samples"].values()):
                run["failed"] = "no saved samples for every experiment"
        log(f"[{SPLIT}] rescoring saved samples of {[s['name'] for s in subs]}")
    else:
        backbone = Backbone()
        subs = [] if args.no_baselines else builtin_submissions()
        if not args.only_baselines:
            subs += [load_submission(Path(p)) for p in args.submission] if args.submission else discover_submissions()
        subs = unique_names(subs)
        log(f"[{SPLIT}] scoring {[s['name'] for s in subs]}")
        for sub in subs:
            t0 = time.time()
            runs[sub["name"]] = run_submission(sub, exp_tasks, backbone, log, args.audit_per_task)
            log(f"[{SPLIT}] ran {sub['name']} in {time.time() - t0:.0f}s")

    world = make_world()
    scores = {"experiments": {exp: {"results": {}} for exp in EXPERIMENTS}}
    summary = {"split": SPLIT, "methods": {}, "experiments": {}}
    for sub in subs:
        run = runs[sub["name"]]
        summary["methods"][sub["name"]] = {"source": sub.get("source"), "sandbox": run.get("sandbox"),
                                           "failed": run["failed"], "independence_audit": run.get("audit")}
    for exp, tasks in exp_tasks.items():
        gt = build_ground_truth(world, exp, tasks, log)
        summary["experiments"][exp] = {
            "n_tasks": len(tasks),
            "limits": [float(v) for v in gt["limits"]],
            "gt_draws": [p["draws"] for p in gt["tasks"]],
            "tau": [p["tau"] for p in gt["tasks"]],
            "dup_delta": [p["dup_delta"] for p in gt["tasks"]],
        }
        entries = [(sub["name"], runs[sub["name"]]) for sub in subs]
        if args.oracle:
            entries.append((ORACLE_NAME, {"failed": None, "samples": {exp: oracle_samples(world, exp, tasks)}, "nfe": {exp: []}}))
            summary["methods"].setdefault(ORACLE_NAME, {"source": "audit"})
        for name, run in entries:
            # a failed run (any task, any experiment, or the audit) gets the
            # worst value of every metric of every experiment
            if run["failed"] is not None:
                metrics, detail = worst_values(exp), {"failed": run["failed"]}
            else:
                try:
                    metrics, detail = score_experiment(exp, tasks, gt, run["samples"][exp])
                except Exception as exc:  # scoring a malformed run must not crash the others
                    metrics, detail = worst_values(exp), {"failed": f"scoring error: {type(exc).__name__}: {exc}"}
            scores["experiments"][exp]["results"][name] = metrics
            detail["nfe_used"] = run["nfe"].get(exp, [])
            if SPLIT == "test":
                detail.pop("per_task", None)
            summary["methods"][name][exp] = detail
            log(f"[{SPLIT}] {exp} {name}: " + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
            if "diagnostics" in detail:
                log(f"[{SPLIT}]     diagnostics: " + ", ".join(f"{k}={v:.4f}" for k, v in detail["diagnostics"].items()))
            if args.save_samples and run["failed"] is None and name != ORACLE_NAME:
                d = Path(args.save_samples)
                d.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(d / f"{name}__{exp}.npz", samples=np.stack(run["samples"][exp]).astype(np.float32))
    # a scoring error in one experiment fails the run in every experiment
    for exp in exp_tasks:
        for name, entry in summary["methods"].items():
            if "failed" in entry.get(exp, {}) and entry.get("failed") is None:
                entry["failed"] = entry[exp]["failed"]
                for e2 in exp_tasks:
                    scores["experiments"][e2]["results"][name] = worst_values(e2)

    summary["log"] = log_lines
    summary["seconds"] = time.time() - t_start
    atomic_write(Path(args.summary), json.dumps(summary, indent=1) + "\n")
    # the score file is replaced in one step, only once every method is scored
    atomic_write(Path(args.scores), json.dumps(scores, indent=2) + "\n")
    log(f"[{SPLIT}] wrote {args.scores} in {time.time() - t_start:.0f}s")


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, path)


if __name__ == "__main__":
    main()
