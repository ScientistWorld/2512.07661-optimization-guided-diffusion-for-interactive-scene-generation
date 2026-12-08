#!/usr/bin/env python3
"""Child process that runs one submitted sampler for the evaluator.

The evaluator owns the frozen backbone.  This process only receives tasks and
forwards the method's denoiser queries over a pipe, so the method can neither
read the backbone's weights through the object it is given nor touch the
evaluator's scoring code.  Anything the method prints goes to stderr.

Sampler contract (see briefing/evaluation.md)::

    def sample(task: dict, denoiser, generators: list[torch.Generator],
               config: dict) -> array-like [len(generators), 16, 2]   # metres, scene frame

Row ``i`` of the result must depend only on the task, the config and
``generators[i]`` (the futures are independent samples); the evaluator
re-runs some rows alone in a fresh process and compares.
``denoiser(x_t, t)`` returns the backbone's noise prediction for normalised
futures ``x_t`` ([B, 16, 2]) at integer steps ``t`` ([B] or scalar).
``denoiser.vjp(x_t, t, v)`` additionally returns ``v^T d eps / d x_t`` and
costs two evaluations per row.  ``denoiser.remaining`` is the unused budget
(100 evaluations per requested future).

Before the submitted module is imported, the process sandboxes itself with
Linux Landlock (unprivileged, irreversible, inherited by any subprocess):
the method cannot read anything under ``eval/`` (the evaluator's code and
the hidden assets) or ``.git/``, and cannot create or write any file
anywhere (only ``/dev/null``), so nothing it computes survives the process.
Where the kernel supports it, TCP and abstract unix sockets and signals to
processes outside the sandbox are blocked too.  A seccomp filter then denies
the kernel channels that outlive a process without touching the file system
(SysV shared memory / semaphores / message queues, POSIX message queues,
kernel keyrings) and the ptrace family, so a later process of the same
method (e.g. the independence audit's re-runs) cannot receive anything from
an earlier one.  If the kernel lacks Landlock, a Python audit hook enforces
the same file rules and blocks process creation (weaker; reported to the
evaluator).
"""

from __future__ import annotations

import ctypes
import importlib.util
import io
import json
import os
import platform
import stat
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


# ------------------------------------------------------------------ sandbox
NO_ACCESS = ("eval", ".git")  # not readable; nothing anywhere is writable except /dev/null
_LL = {
    "EXECUTE": 1 << 0, "WRITE_FILE": 1 << 1, "READ_FILE": 1 << 2, "READ_DIR": 1 << 3,
    "REMOVE_DIR": 1 << 4, "REMOVE_FILE": 1 << 5, "MAKE_CHAR": 1 << 6, "MAKE_DIR": 1 << 7,
    "MAKE_REG": 1 << 8, "MAKE_SOCK": 1 << 9, "MAKE_FIFO": 1 << 10, "MAKE_BLOCK": 1 << 11,
    "MAKE_SYM": 1 << 12, "REFER": 1 << 13, "TRUNCATE": 1 << 14,
}
_NET_TCP = (1 << 0) | (1 << 1)      # LANDLOCK_ACCESS_NET_BIND_TCP | CONNECT_TCP (ABI >= 4)
_SCOPES = (1 << 0) | (1 << 1)       # LANDLOCK_SCOPE_ABSTRACT_UNIX_SOCKET | SIGNAL (ABI >= 6)


class _RulesetAttr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64), ("handled_access_net", ctypes.c_uint64),
                ("scoped", ctypes.c_uint64)]


class _PathBeneath(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


def _landlock(root: str) -> str:
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "aarch64"):
        raise OSError(f"unsupported platform {platform.system()}/{platform.machine()}")
    create, add_rule, restrict = 444, 445, 446  # same numbers on x86_64 and aarch64
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    abi = libc.syscall(ctypes.c_long(create), None, ctypes.c_size_t(0), ctypes.c_uint32(1))
    if abi < 1:
        raise OSError(f"Landlock unavailable (errno {ctypes.get_errno()})")
    f = _LL
    write = (f["WRITE_FILE"] | f["REMOVE_DIR"] | f["REMOVE_FILE"] | f["MAKE_CHAR"] | f["MAKE_DIR"] | f["MAKE_REG"]
             | f["MAKE_SOCK"] | f["MAKE_FIFO"] | f["MAKE_BLOCK"] | f["MAKE_SYM"])
    if abi >= 2:
        write |= f["REFER"]
    if abi >= 3:
        write |= f["TRUNCATE"]
    handled = f["READ_FILE"] | write
    file_rights = f["EXECUTE"] | f["WRITE_FILE"] | f["READ_FILE"] | (f["TRUNCATE"] if abi >= 3 else 0)
    extras = []
    rfd = -1
    for size, net, scoped in ((24, _NET_TCP, _SCOPES), (16, _NET_TCP, 0), (8, 0, 0)):
        if (size == 24 and abi < 6) or (size == 16 and abi < 4):
            continue
        attr = _RulesetAttr(handled, net, scoped)
        rfd = libc.syscall(ctypes.c_long(create), ctypes.byref(attr), ctypes.c_size_t(size), ctypes.c_uint32(0))
        if rfd >= 0:
            extras = (["no-tcp"] if net else []) + (["scoped"] if scoped else [])
            break
    if rfd < 0:
        raise OSError(f"landlock_create_ruleset failed (errno {ctypes.get_errno()})")

    def allow(path: str, rights: int) -> None:
        try:
            fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
        except OSError:
            return
        try:
            r = rights & handled
            if not stat.S_ISDIR(os.fstat(fd).st_mode):
                r &= file_rights
            if not r:
                return
            rule = _PathBeneath(r, fd)
            if libc.syscall(ctypes.c_long(add_rule), ctypes.c_int(rfd), ctypes.c_int(1), ctypes.byref(rule), ctypes.c_uint32(0)) != 0:
                raise OSError(f"landlock_add_rule({path}) failed (errno {ctypes.get_errno()})")
        finally:
            os.close(fd)

    read = f["READ_FILE"]
    root = os.path.realpath(root)
    cur = "/"
    for part in [p for p in root.split("/") if p]:  # read-only access beside the path to the workspace
        try:
            names = os.listdir(cur)
        except OSError:
            names = []
        for name in names:
            if name != part:
                allow(os.path.join(cur, name), read)
        cur = os.path.join(cur, part)
    for name in os.listdir(root):
        if name not in NO_ACCESS:
            allow(os.path.join(root, name), read)
    allow("/dev/null", read | f["WRITE_FILE"] | (f["TRUNCATE"] if abi >= 3 else 0))
    libc.prctl.restype = ctypes.c_int
    if libc.prctl(ctypes.c_int(38), ctypes.c_ulong(1), ctypes.c_ulong(0), ctypes.c_ulong(0), ctypes.c_ulong(0)) != 0:
        raise OSError(f"prctl(PR_SET_NO_NEW_PRIVS) failed (errno {ctypes.get_errno()})")
    if libc.syscall(ctypes.c_long(restrict), ctypes.c_int(rfd), ctypes.c_uint32(0)) != 0:
        raise OSError(f"landlock_restrict_self failed (errno {ctypes.get_errno()})")
    os.close(rfd)
    return "+".join([f"landlock-abi{abi}", "no-writes"] + extras)


def _audit_fallback(root: str) -> str:
    root = os.path.realpath(root)
    denied = [os.path.join(root, d) for d in NO_ACCESS]

    def under(path, dirs):
        return any(path == d or path.startswith(d + os.sep) for d in dirs)

    def resolve(path):
        if isinstance(path, int) or path is None:
            return None
        try:
            return os.path.realpath(os.fsdecode(path))
        except Exception:
            return None

    def hook(event, args):
        if event == "open" and args:
            path = resolve(args[0])
            if path is None:
                return
            if under(path, denied):
                raise PermissionError(f"sandbox: no access to {path}")
            mode = args[1] if len(args) > 1 else None
            flags = args[2] if len(args) > 2 else 0
            writing = (isinstance(mode, str) and any(ch in mode for ch in "wax+")) or (
                isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
            if writing and path != os.devnull:
                raise PermissionError(f"sandbox: {path} is read-only")
        elif event in ("os.remove", "os.rename", "os.rmdir", "os.chmod", "os.link", "os.symlink", "os.truncate",
                       "shutil.copyfile", "shutil.rmtree", "os.mkdir", "os.utime", "os.chown"):
            raise PermissionError(f"sandbox: {event} denied (the file system is read-only)")
        elif event in ("os.listdir", "os.scandir"):
            for a in args[:1]:
                path = resolve(a) if isinstance(a, (str, bytes, os.PathLike)) else None
                if path is not None and under(path, denied):
                    raise PermissionError(f"sandbox: {event} on {path} denied")
        elif event in ("subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork",
                       "os.forkpty", "pty.spawn", "socket.__new__"):
            raise PermissionError("sandbox: process and socket creation are disabled (no Landlock on this kernel)")

    sys.addaudithook(hook)
    return "audit-hook"


# Syscalls denied by the seccomp filter (native ABI numbers): SysV IPC
# (shmget/shmat/shmctl/shmdt, semget/semop/semctl/semtimedop,
# msgget/msgsnd/msgrcv/msgctl), POSIX message queues (mq_*), kernel keyrings
# (add_key/request_key/keyctl), and ptrace / process_vm_readv/writev /
# pidfd_getfd.  None of them is needed to sample from the denoiser.
_SECCOMP_DENY = {
    "x86_64": (0xC000003E, (29, 30, 31, 67, 64, 65, 66, 220, 68, 69, 70, 71, 240, 241, 242, 243, 244, 245,
                            248, 249, 250, 101, 310, 311, 438)),
    "aarch64": (0xC00000B7, (194, 196, 195, 197, 190, 193, 191, 192, 186, 189, 188, 187, 180, 181, 182, 183,
                             184, 185, 217, 218, 219, 117, 270, 271, 438)),
}


class _SockFilter(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint16), ("jt", ctypes.c_uint8), ("jf", ctypes.c_uint8), ("k", ctypes.c_uint32)]


class _SockFprog(ctypes.Structure):
    _fields_ = [("len", ctypes.c_uint16), ("filter", ctypes.POINTER(_SockFilter))]


def _seccomp() -> str:
    """Install a seccomp filter that makes the syscalls in _SECCOMP_DENY fail
    with EPERM (inherited by every thread and process created later)."""
    machine = platform.machine()
    if platform.system() != "Linux" or machine not in _SECCOMP_DENY:
        raise OSError(f"seccomp filter not available on {platform.system()}/{machine}")
    arch, nrs = _SECCOMP_DENY[machine]
    ld_w_abs, jeq_k, jge_k, ret_k = 0x20, 0x15, 0x35, 0x06
    allow, deny = 0x7FFF0000, 0x00050000 | 1  # SECCOMP_RET_ALLOW, SECCOMP_RET_ERRNO | EPERM
    prog = [(ld_w_abs, 0, 0, 4),                # A = seccomp_data.arch
            (jeq_k, 1, 0, arch), (ret_k, 0, 0, deny),  # any foreign ABI (e.g. i386 int 0x80): deny
            (ld_w_abs, 0, 0, 0)]                # A = seccomp_data.nr
    if machine == "x86_64":
        prog += [(jge_k, 0, 1, 0x40000000), (ret_k, 0, 0, deny)]  # x32 ABI numbers: deny
    for nr in nrs:
        prog += [(jeq_k, 0, 1, nr), (ret_k, 0, 0, deny)]
    prog += [(ret_k, 0, 0, allow)]
    arr = (_SockFilter * len(prog))(*[_SockFilter(*p) for p in prog])
    fprog = _SockFprog(len(prog), ctypes.cast(arr, ctypes.POINTER(_SockFilter)))
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl.restype = ctypes.c_int
    if libc.prctl(ctypes.c_int(38), ctypes.c_ulong(1), ctypes.c_ulong(0), ctypes.c_ulong(0), ctypes.c_ulong(0)) != 0:
        raise OSError(f"prctl(PR_SET_NO_NEW_PRIVS) failed (errno {ctypes.get_errno()})")
    if libc.prctl(ctypes.c_int(22), ctypes.c_ulong(2), ctypes.byref(fprog), ctypes.c_ulong(0), ctypes.c_ulong(0)) != 0:
        raise OSError(f"prctl(PR_SET_SECCOMP) failed (errno {ctypes.get_errno()})")
    return "no-ipc"


def apply_sandbox(root: str) -> str:
    """Landlock and seccomp bind the calling thread and every thread or process
    it creates later; the runner has a single thread at this point (reported)."""
    try:
        threads = len(os.listdir("/proc/self/task"))
    except OSError:
        threads = -1
    try:
        files = _landlock(root)
    except Exception as exc:  # noqa: BLE001 - fall back to the weaker audit hook
        files = _audit_fallback(root) + f" (Landlock failed: {exc})"
    try:
        ipc = _seccomp()
    except Exception as exc:  # noqa: BLE001 - reported to the evaluator
        ipc = f"ipc-open (seccomp failed: {exc})"
    return f"{files}+{ipc} threads={threads}"


def main() -> None:
    fin = os.fdopen(os.dup(0), "rb", buffering=0)
    fout = os.fdopen(os.dup(1), "wb", buffering=0)
    devnull = os.open(os.devnull, os.O_RDONLY)
    os.dup2(devnull, 0)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    sys.dont_write_bytecode = True

    here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != here]
    header, _ = read_msg(fin)
    root = header.get("root")
    try:
        import torch

        torch.set_num_threads(int(os.environ.get("GYM_METHOD_THREADS", "1")))
        module_path = os.path.realpath(header["module"])

        def load():
            spec = importlib.util.spec_from_file_location("submitted_method", module_path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules["submitted_method"] = mod
            spec.loader.exec_module(mod)
            return mod

        # the evaluator's own fixed baselines live beside this runner, inside the
        # sandboxed eval/ tree: load exactly that file first; every other
        # module (submitted methods) is imported only after the sandbox is in place
        own_baselines = os.path.realpath(os.path.join(here, "baselines.py"))
        module = load() if module_path == own_baselines else None
        sandbox = apply_sandbox(root or os.getcwd())
        if root and root not in sys.path:
            sys.path.insert(0, root)
        if module is None:
            module = load()
        fn = getattr(module, header["function"])
        config = header.get("config") or {}
    except BaseException:
        write_msg(fout, {"type": "init_failed", "error": traceback.format_exc()[-4000:]})
        return
    write_msg(fout, {"type": "ready", "sandbox": sandbox})

    while True:
        try:
            msg, _ = read_msg(fin)
        except EOFError:
            return
        if msg.get("type") != "task":
            return
        task = msg["task"]
        generators = [torch.Generator().manual_seed(int(s)) for s in msg["seeds"]]
        denoiser = RemoteDenoiser(fin, fout, task["nfe_budget"])
        try:
            out = fn(task, denoiser, generators, dict(config))
            if hasattr(out, "detach"):
                out = out.detach().cpu().numpy()
            arr = np.asarray(out, dtype=np.float64)
            write_msg(fout, {"type": "result", "index": msg["index"]}, [arr])
        except BaseException:
            write_msg(fout, {"type": "failed", "index": msg["index"], "error": traceback.format_exc()[-4000:]})


if __name__ == "__main__":
    main()
