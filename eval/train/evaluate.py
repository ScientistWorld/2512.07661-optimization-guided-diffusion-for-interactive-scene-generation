#!/usr/bin/env python3
"""Evaluator for guided trajectory generation on a frozen diffusion backbone.

For every method on disk (``method/**/submission.json`` and
``outputs/*/submission.json``) plus the evaluator's own fixed baselines, this
script:

1. starts the method's sampler in an isolated child process,
2. sends it each task (observed history, goal, optional obstacle, diffusion
   schedule, normalisation) together with a seeded generator,
3. answers the child's denoiser queries with the frozen backbone it owns,
   counting network evaluations against a fixed per-task budget,
4. after the method has returned, draws the exact ground-truth conditional
   futures from the world simulator and scores the returned samples.

Every number is recomputed here from the raw samples.  A method that crashes,
exceeds the budget, or returns samples of the wrong shape or with impossible
values on any task of an experiment gets the worst value of every metric of
that experiment.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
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
GT_COND = 1536
GT_BANK_COND = 1024
GT_UNCOND = 16_384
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
METRIC_SPECS = {  # name -> (higher_is_better, worst value)
    "valid_rate": (True, 0.0),
    "goal_success_rate": (True, 0.0),
    "collision_rate": (False, 1.0),
    "kinematic_feasibility_rate": (True, 0.0),
    "off_manifold_rate": (False, 1.0),
    "realism_energy_distance": (False, ED_MAX),
    "speed_jsd_1e3": (False, JSD_MAX),
    "accel_jsd_1e3": (False, JSD_MAX),
    "yaw_rate_jsd_1e3": (False, JSD_MAX),
}


def experiment_metrics(exp: str) -> list[str]:
    names = list(METRIC_SPECS)
    if not EXPERIMENTS[exp]["obstacle"]:
        names.remove("collision_rate")
    return names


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
        return {
            "name": name,
            "module": str(module),
            "function": str(spec.get("function", "sample")),
            "config": spec.get("config", {}) or {},
            "seed_offset": int(spec.get("seed_offset", 0)),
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
    def __init__(self) -> None:
        self.model, self.meta = load_backbone(WEIGHTS, META)
        self.num_steps = int(self.meta["diffusion"]["num_steps"])

    def eps(self, x: np.ndarray, t: np.ndarray, cond: torch.Tensor) -> np.ndarray:
        xt, tt = self._check(x, t)
        with torch.no_grad():
            out = self.model(xt, tt, cond.expand(xt.shape[0], -1))
        return out.numpy().astype(np.float32)

    def vjp(self, x: np.ndarray, t: np.ndarray, v: np.ndarray, cond: torch.Tensor):
        xt, tt = self._check(x, t)
        vt = torch.from_numpy(np.asarray(v, dtype=np.float32))
        if vt.shape != xt.shape:
            raise ValueError("vjp cotangent must match x")
        xt = xt.clone().requires_grad_(True)
        with torch.enable_grad():
            out = self.model(xt, tt, cond.expand(xt.shape[0], -1))
            (grad,) = torch.autograd.grad((out * vt).sum(), xt)
        return out.detach().numpy().astype(np.float32), grad.numpy().astype(np.float32)

    def _check(self, x, t):
        x = np.asarray(x)
        t = np.asarray(t)
        if x.ndim != 3 or x.shape[1:] != (16, 2) or not (1 <= x.shape[0] <= MAX_BATCH):
            raise ValueError(f"x_t must be [B,16,2] with 1<=B<={MAX_BATCH}, got {x.shape}")
        if t.shape != (x.shape[0],) or not np.issubdtype(t.dtype, np.integer):
            raise ValueError("t must be an integer vector of length B")
        if t.min() < 0 or t.max() >= self.num_steps:
            raise ValueError("t out of range")
        return torch.from_numpy(x.astype(np.float32)), torch.from_numpy(t.astype(np.int64))


def public_task(task: dict, exp: str, meta: dict, budget: int) -> dict:
    return {
        "experiment": exp,
        "dt": DT,
        "history": task["history"],
        "horizon": 16,
        "goal": task["goal"],
        "goal_radius": task["goal_radius"],
        "obstacle": task["obstacle"],
        "n_samples": N_SAMPLES,
        "nfe_budget": budget,
        "diffusion": meta["diffusion"],
        "normalization": meta["normalization"],
    }


def run_submission(sub: dict, exp_tasks: dict, backbone: Backbone, log) -> dict:
    """Run one submission on every task.  Returns {exp: {"samples": [...], "failed": str|None, "nfe": [...]}}."""
    out = {exp: {"samples": [None] * len(tasks), "failed": None, "nfe": [0] * len(tasks)} for exp, tasks in exp_tasks.items()}
    if "broken" in sub:
        for exp in out:
            out[exp]["failed"] = f"broken submission: {sub['broken']}"
        return out
    budget = N_SAMPLES * backbone.num_steps
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    proc = subprocess.Popen([sys.executable, str(RUNNER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=str(ROOT), env=env)
    child_dead = None
    try:
        write_msg(proc.stdin, {"type": "init", "module": sub["module"], "function": sub["function"], "config": sub["config"], "root": str(ROOT)})
        hdr, _ = read_msg(proc.stdout)
        if hdr.get("type") != "ready":
            child_dead = f"init failed: {hdr.get('error', hdr)}"
    except Exception as exc:
        child_dead = f"init failed: {type(exc).__name__}: {exc}"

    for exp, tasks in exp_tasks.items():
        for i, task in enumerate(tasks):
            if child_dead is not None:
                out[exp]["failed"] = out[exp]["failed"] or child_dead
                continue
            if out[exp]["failed"] is not None:
                continue  # experiment already failed; skip the rest of it
            cond = history_features(torch.tensor([task["history"]], dtype=torch.float32))
            seed = METHOD_SEED_BASE + 7919 * i + 104_729 * sub.get("seed_offset", 0) + (0 if exp.startswith("goal_reaching") else 500_009)
            used, violated, result, error = 0, False, None, None
            try:
                write_msg(proc.stdin, {"type": "task", "index": i, "seed": int(seed), "task": public_task(task, exp, backbone.meta, budget)})
                while True:
                    hdr, arrs = read_msg(proc.stdout)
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
                                reply = [backbone.eps(arrs[0], arrs[1], cond)]
                            else:
                                reply = list(backbone.vjp(arrs[0], arrs[1], arrs[2], cond))
                            used += cost
                            write_msg(proc.stdin, {"type": kind}, reply)
                        except Exception as exc:
                            write_msg(proc.stdin, {"type": "error", "message": f"{type(exc).__name__}: {exc}"})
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
                child_dead = f"child died: {type(exc).__name__}: {exc}"
                error = child_dead
            out[exp]["nfe"][i] = used
            if error is None and violated:
                error = "NFE budget exceeded"
            if error is None:
                error = check_samples(result)
            if error is not None:
                out[exp]["failed"] = f"task {i}: {error}"
                log(f"[{SPLIT}] {sub['name']} {exp} FAILED on task {i}: {error.splitlines()[-1] if error else ''}")
                continue
            out[exp]["samples"][i] = np.asarray(result, dtype=np.float64)
    try:
        write_msg(proc.stdin, {"type": "exit"})
    except Exception:
        pass
    try:
        proc.wait(timeout=120)
    except Exception:
        proc.kill()
        proc.wait()
    return out


def check_samples(result) -> str | None:
    if result is None:
        return "no samples returned"
    arr = np.asarray(result)
    if arr.dtype.kind not in "fiu":
        return f"samples must be numeric, got {arr.dtype}"
    if arr.shape != (N_SAMPLES, 16, 2):
        return f"samples must have shape ({N_SAMPLES}, 16, 2), got {arr.shape}"
    arr = arr.astype(np.float64)
    if not np.isfinite(arr).all():
        return "samples contain non-finite values"
    if np.abs(arr).max() > MAX_ABS_COORD:
        return f"samples contain impossible coordinates (|x| > {MAX_ABS_COORD} m)"
    return None


# ------------------------------------------------------------- ground truth
def kinematics(history: torch.Tensor, X: torch.Tensor):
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
    return maxima, fut_speed, lon_f, yaw_f[mov_f]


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


def jsd_1e3(a: np.ndarray, b: np.ndarray, lo: float, hi: float, bins: int) -> float:
    ha, _ = np.histogram(np.clip(a, lo, hi), bins=bins, range=(lo, hi))
    hb, _ = np.histogram(np.clip(b, lo, hi), bins=bins, range=(lo, hi))
    p = ha / max(ha.sum(), 1)
    q = hb / max(hb.sum(), 1)
    mid = 0.5 * (p + q)

    def kl(x, y):
        mask = x > 0
        return float(np.sum(x[mask] * np.log(x[mask] / y[mask])))

    return 1000.0 * (0.5 * kl(p, mid) + 0.5 * kl(q, mid))


def build_ground_truth(world, exp: str, tasks: list[dict], log) -> dict:
    per_task = []
    t0 = time.time()
    for i, task in enumerate(tasks):
        g = torch.Generator().manual_seed(GT_SEED_BASE + 1009 * i + (0 if exp.startswith("goal_reaching") else 777_767))
        state = torch.tensor(task["state"], dtype=torch.float32).view(1, 3)
        goal = torch.tensor(task["goal"], dtype=torch.float32)
        radius = float(task["goal_radius"])
        obstacle = task["obstacle"]

        def accept(f, goal=goal, radius=radius, obstacle=obstacle):
            ok = (f[:, -1] - goal).norm(dim=-1) <= radius
            if obstacle is not None:
                ok = ok & ~collides(f, torch.tensor(obstacle["center"], dtype=f.dtype), float(obstacle["radius"]))
            return ok

        cond, draws = world.sample_conditional(state, g, accept, GT_COND)
        if cond.shape[0] < 256:
            raise RuntimeError(f"{exp} task {i}: only {cond.shape[0]} ground-truth futures after {draws} draws")
        uncond, _ = world.sample_futures(state.expand(GT_UNCOND, -1), g)
        cond = cond.double()
        uncond = uncond.double()
        n_bank = min(GT_BANK_COND, cond.shape[0] // 2)
        bank_cond, hold = cond[:n_bank], cond[n_bank:]
        bank = nn_features(torch.cat([bank_cond, uncond], 0))
        hold_nn = nn_distance(nn_features(hold), bank)
        tau = TAU_MULT * float(torch.quantile(hold_nn, TAU_QUANTILE))
        history = torch.tensor(task["history"], dtype=torch.float64)
        per_task.append({"hold": hold, "bank": bank, "tau": tau, "history": history, "draws": draws, "n_cond": int(cond.shape[0]),
                         "maxima": torch.cat([kinematics(history, hold)[0], kinematics(history, uncond)[0]], 0)})
    maxima = torch.cat([p["maxima"] for p in per_task], 0)
    limits = torch.tensor(LIMIT_MULT, dtype=torch.float64) * torch.quantile(maxima, LIMIT_QUANTILE, dim=0)
    gt_speed, gt_lon, gt_yaw = [], [], []
    for p in per_task:
        _, sp, lo, yw = kinematics(p["history"], p["hold"])
        gt_speed.append(sp.flatten().numpy())
        gt_lon.append(lo.flatten().numpy())
        gt_yaw.append(yw.flatten().numpy())
    log(f"[{SPLIT}] ground truth for {exp}: {len(tasks)} tasks in {time.time() - t0:.0f}s; limits {[round(float(v), 2) for v in limits]}")
    return {
        "tasks": per_task,
        "limits": limits,
        "gt_speed": np.concatenate(gt_speed),
        "gt_lon": np.concatenate(gt_lon),
        "gt_yaw": np.concatenate(gt_yaw),
    }


def score_experiment(exp: str, tasks: list[dict], gt: dict, samples: list[np.ndarray]) -> tuple[dict, dict]:
    valid, success, collision, feasible, offman = [], [], [], [], []
    eds, sp_all, lon_all, yaw_all = [], [], [], []
    for task, ref, arr in zip(tasks, gt["tasks"], samples):
        X = torch.from_numpy(arr)
        goal = torch.tensor(task["goal"], dtype=torch.float64)
        ok_goal = (X[:, -1] - goal).norm(dim=-1) <= float(task["goal_radius"])
        if task["obstacle"] is not None:
            col = collides(X, torch.tensor(task["obstacle"]["center"], dtype=torch.float64), float(task["obstacle"]["radius"]))
        else:
            col = torch.zeros(X.shape[0], dtype=torch.bool)
        maxima, sp, lo, yw = kinematics(ref["history"], X)
        feas = (maxima <= gt["limits"][None, :]).all(dim=1)
        off = nn_distance(nn_features(X), ref["bank"]) > ref["tau"]
        valid.append(ok_goal & ~col & feas & ~off)
        success.append(ok_goal)
        collision.append(col)
        feasible.append(feas)
        offman.append(off)
        eds.append(energy_distance(X, ref["hold"]))
        sp_all.append(sp.flatten().numpy())
        lon_all.append(lo.flatten().numpy())
        yaw_all.append(yw.flatten().numpy())

    def rate(parts):
        return float(torch.cat(parts).double().mean())

    metrics = {
        "valid_rate": rate(valid),
        "goal_success_rate": rate(success),
        "collision_rate": rate(collision),
        "kinematic_feasibility_rate": rate(feasible),
        "off_manifold_rate": rate(offman),
        "realism_energy_distance": float(min(max(np.mean(eds), -ED_MAX), ED_MAX)),
        "speed_jsd_1e3": jsd_1e3(np.concatenate(sp_all), gt["gt_speed"], 0.0, 25.0, 50),
        "accel_jsd_1e3": jsd_1e3(np.concatenate(lon_all), gt["gt_lon"], -6.0, 6.0, 48),
        "yaw_rate_jsd_1e3": jsd_1e3(np.concatenate(yaw_all), gt["gt_yaw"], -0.8, 0.8, 64) if sum(len(y) for y in yaw_all) else JSD_MAX,
    }
    worst = worst_values(exp)
    metrics = {m: (metrics[m] if math.isfinite(metrics[m]) else worst[m]) for m in experiment_metrics(exp)}
    per_task = [{"valid": float(v.double().mean()), "goal": float(s.double().mean()), "ed": e} for v, s, e in zip(valid, success, eds)]
    return metrics, {"per_task": per_task}


# ---------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", default=str(DEFAULT_SCORES))
    parser.add_argument("--summary", default=str(DEFAULT_SUMMARY))
    parser.add_argument("--submission", action="append", default=[], help="explicit submission.json (replaces discovery)")
    parser.add_argument("--no-baselines", action="store_true")
    parser.add_argument("--only-baselines", action="store_true")
    parser.add_argument("--max-tasks", type=int, default=None, help="development smoke tests only")
    parser.add_argument("--save-samples", default=None, help="directory to save raw samples (npz per method)")
    args = parser.parse_args()

    torch.set_num_threads(1)
    log_lines: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    t_start = time.time()
    payload = json.loads(TASKS.read_text())
    exp_tasks = {exp: payload["experiments"][exp][: args.max_tasks] for exp in EXPERIMENTS}
    backbone = Backbone()
    subs = [] if args.no_baselines else builtin_submissions()
    if not args.only_baselines:
        subs += [load_submission(Path(p)) for p in args.submission] if args.submission else discover_submissions()
    subs = unique_names(subs)
    log(f"[{SPLIT}] scoring {[s['name'] for s in subs]}")

    runs = {}
    for sub in subs:
        t0 = time.time()
        runs[sub["name"]] = run_submission(sub, exp_tasks, backbone, log)
        log(f"[{SPLIT}] ran {sub['name']} in {time.time() - t0:.0f}s")

    world = make_world()
    scores = {"experiments": {exp: {"results": {}} for exp in EXPERIMENTS}}
    summary = {"split": SPLIT, "methods": {}, "experiments": {}}
    for exp, tasks in exp_tasks.items():
        gt = build_ground_truth(world, exp, tasks, log)
        summary["experiments"][exp] = {
            "limits": [float(v) for v in gt["limits"]],
            "gt_draws": [p["draws"] for p in gt["tasks"]],
            "tau": [p["tau"] for p in gt["tasks"]],
        }
        for sub in subs:
            run = runs[sub["name"]][exp]
            if run["failed"] is not None:
                metrics, detail = worst_values(exp), {"failed": run["failed"]}
            else:
                try:
                    metrics, detail = score_experiment(exp, tasks, gt, run["samples"])
                except Exception as exc:  # scoring a malformed run must not crash the others
                    metrics, detail = worst_values(exp), {"failed": f"scoring error: {exc}"}
            scores["experiments"][exp]["results"][sub["name"]] = metrics
            detail["nfe_used"] = run["nfe"]
            summary["methods"].setdefault(sub["name"], {"source": sub.get("source")})[exp] = detail
            log(f"[{SPLIT}] {exp} {sub['name']}: " + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
            if args.save_samples and run["failed"] is None:
                d = Path(args.save_samples)
                d.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(d / f"{sub['name']}__{exp}.npz", samples=np.stack(run["samples"]).astype(np.float32))

    Path(args.scores).parent.mkdir(parents=True, exist_ok=True)
    Path(args.scores).write_text(json.dumps(scores, indent=2) + "\n")
    summary["log"] = log_lines
    summary["seconds"] = time.time() - t_start
    Path(args.summary).write_text(json.dumps(summary, indent=1) + "\n")
    log(f"[{SPLIT}] wrote {args.scores} in {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
