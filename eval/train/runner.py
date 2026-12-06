#!/usr/bin/env python3
"""Child process that runs one submitted sampler for the evaluator.

The evaluator owns the frozen backbone.  This process only receives tasks and
forwards the method's denoiser queries over a pipe, so the method can neither
read the backbone's weights through the object it is given nor touch the
evaluator's scoring code.  Anything the method prints goes to stderr.

Sampler contract (see briefing/evaluation.md)::

    def sample(task: dict, denoiser, n_samples: int, generator: torch.Generator,
               config: dict) -> array-like [n_samples, 16, 2]   # metres, scene frame

``denoiser(x_t, t)`` returns the backbone's noise prediction for normalised
futures ``x_t`` ([B, 16, 2]) at integer steps ``t`` ([B] or scalar).
``denoiser.vjp(x_t, t, v)`` additionally returns ``v^T d eps / d x_t`` and
costs two evaluations per row.  ``denoiser.remaining`` is the unused budget.
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import struct
import sys
import traceback

import numpy as np


def _read_exact(f, n):
    chunks, got = [], 0
    while got < n:
        chunk = f.read(n - got)
        if not chunk:
            raise EOFError("parent closed the pipe")
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)


def write_msg(f, header, arrays=()):
    hb = json.dumps(header).encode("utf-8")
    parts = [struct.pack("<I", len(hb)), hb, struct.pack("<I", len(arrays))]
    for a in arrays:
        buf = io.BytesIO()
        np.save(buf, np.ascontiguousarray(a), allow_pickle=False)
        b = buf.getvalue()
        parts += [struct.pack("<Q", len(b)), b]
    f.write(b"".join(parts))
    f.flush()


def read_msg(f):
    (hl,) = struct.unpack("<I", _read_exact(f, 4))
    header = json.loads(_read_exact(f, hl).decode("utf-8"))
    (na,) = struct.unpack("<I", _read_exact(f, 4))
    arrays = []
    for _ in range(na):
        (al,) = struct.unpack("<Q", _read_exact(f, 8))
        arrays.append(np.load(io.BytesIO(_read_exact(f, al)), allow_pickle=False))
    return header, arrays


class BudgetExceeded(RuntimeError):
    pass


class RemoteDenoiser:
    """Counted proxy for the evaluator's frozen backbone."""

    def __init__(self, fin, fout, budget: int) -> None:
        self._fin, self._fout = fin, fout
        self.budget = int(budget)
        self.used = 0

    @property
    def remaining(self) -> int:
        return self.budget - self.used

    def _prepare(self, x, t):
        import torch

        xt = torch.as_tensor(x)
        xn = xt.detach().to("cpu", torch.float32).numpy()
        tn = np.asarray(torch.as_tensor(t).detach().cpu().numpy()).astype(np.int64).reshape(-1)
        if tn.size == 1 and xn.shape[0] != 1:
            tn = np.full((xn.shape[0],), int(tn[0]), dtype=np.int64)
        return xt, xn, tn

    def _call(self, kind, arrays, cost):
        write_msg(self._fout, {"type": kind}, arrays)
        header, out = read_msg(self._fin)
        if header.get("type") == "error":
            msg = header.get("message", "denoiser error")
            if "budget" in msg:
                raise BudgetExceeded(msg)
            raise RuntimeError(msg)
        self.used += cost
        return out

    def __call__(self, x, t):
        import torch

        xt, xn, tn = self._prepare(x, t)
        (eps,) = self._call("eps", [xn, tn], xn.shape[0])
        return torch.from_numpy(eps).to(device=xt.device, dtype=xt.dtype if xt.is_floating_point() else torch.float32)

    def vjp(self, x, t, v):
        import torch

        xt, xn, tn = self._prepare(x, t)
        vn = torch.as_tensor(v).detach().to("cpu", torch.float32).numpy()
        eps, grad = self._call("vjp", [xn, tn, vn], 2 * xn.shape[0])
        dt = xt.dtype if xt.is_floating_point() else torch.float32
        return torch.from_numpy(eps).to(xt.device, dt), torch.from_numpy(grad).to(xt.device, dt)


def main() -> None:
    fin = os.fdopen(os.dup(0), "rb", buffering=0)
    fout = os.fdopen(os.dup(1), "wb", buffering=0)
    devnull = os.open(os.devnull, os.O_RDONLY)
    os.dup2(devnull, 0)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != here]
    header, _ = read_msg(fin)
    root = header.get("root")
    if root and root not in sys.path:
        sys.path.insert(0, root)
    try:
        import torch

        torch.set_num_threads(int(os.environ.get("GYM_METHOD_THREADS", "1")))
        spec = importlib.util.spec_from_file_location("submitted_method", header["module"])
        module = importlib.util.module_from_spec(spec)
        sys.modules["submitted_method"] = module
        spec.loader.exec_module(module)
        fn = getattr(module, header["function"])
        config = header.get("config") or {}
    except BaseException:
        write_msg(fout, {"type": "init_failed", "error": traceback.format_exc()[-4000:]})
        return
    write_msg(fout, {"type": "ready"})

    while True:
        try:
            msg, _ = read_msg(fin)
        except EOFError:
            return
        if msg.get("type") != "task":
            return
        task = msg["task"]
        generator = torch.Generator().manual_seed(int(msg["seed"]))
        denoiser = RemoteDenoiser(fin, fout, task["nfe_budget"])
        try:
            out = fn(task, denoiser, int(task["n_samples"]), generator, dict(config))
            if hasattr(out, "detach"):
                out = out.detach().cpu().numpy()
            arr = np.asarray(out, dtype=np.float64)
            write_msg(fout, {"type": "result", "index": msg["index"]}, [arr])
        except BaseException:
            write_msg(fout, {"type": "failed", "index": msg["index"], "error": traceback.format_exc()[-4000:]})


if __name__ == "__main__":
    main()
