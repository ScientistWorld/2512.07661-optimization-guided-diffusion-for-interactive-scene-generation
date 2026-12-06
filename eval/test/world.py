"""Hidden test-split world of single-vehicle trajectories.

Same scene format as the visible train world (2 s history at 0.5 s, 8 s /
16-frame future, current position at the origin heading +x) but a different
behaviour repertoire and different dynamics constants:

  steady curve, swerve (lateral nudge and return), lane change with speed-up,
  gentle turn / fork, slow-down without stopping, speed-up.

The future depends on the history only through the current state
``(v0, a0, w0)``, so the exact conditional distribution of futures given a
history can be sampled by the test evaluator.  This file, the backbone trained
on it and the task instances are the hidden test answers' generator: they live
only in eval/test/.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

DT = 0.5
HIST = 4
HORIZON = 16
FINE = 5
FS = DT / FINE


def _rand(shape, g: torch.Generator) -> Tensor:
    return torch.rand(shape, generator=g, device=g.device)


def _randn(shape, g: torch.Generator) -> Tensor:
    return torch.randn(shape, generator=g, device=g.device)


def _uniform(shape, g, lo: float, hi: float) -> Tensor:
    return lo + (hi - lo) * _rand(shape, g)


def smoothstep(u: Tensor) -> Tensor:
    u = u.clamp(0.0, 1.0)
    return 0.5 - 0.5 * torch.cos(math.pi * u)


def int_smoothstep(u: Tensor) -> Tensor:
    """Integral of smoothstep from 0 to u (u >= 0)."""
    uc = u.clamp(0.0, 1.0)
    inside = 0.5 * uc - 0.5 * torch.sin(math.pi * uc) / math.pi
    return inside + (u - 1.0).clamp_min(0.0)


def bump(u: Tensor) -> Tensor:
    inside = (u > 0.0) & (u < 1.0)
    return torch.where(inside, torch.sin(math.pi * u.clamp(0.0, 1.0)), torch.zeros_like(u))


def full_sine(u: Tensor) -> Tensor:
    inside = (u > 0.0) & (u < 1.0)
    return torch.where(inside, torch.sin(2.0 * math.pi * u.clamp(0.0, 1.0)), torch.zeros_like(u))


def integrate(v: Tensor, psi: Tensor) -> Tensor:
    ux, uy = torch.cos(psi), torch.sin(psi)
    vx, vy = v * ux, v * uy
    dx = 0.5 * FS * (vx[:, :-1] + vx[:, 1:])
    dy = 0.5 * FS * (vy[:, :-1] + vy[:, 1:])
    return torch.stack([dx.cumsum(1), dy.cumsum(1)], dim=-1)


class HiddenWorld:
    name = "test_hidden"
    v_range = (4.0, 16.0)
    a0_std, a0_clip = 0.6, 1.8
    w0_std, w0_clip = 0.03, 0.10
    tau_a = 1.0
    tau_w = 2.5
    v_max = 24.0
    maneuver_probs = (0.20, 0.20, 0.20, 0.15, 0.15, 0.10)
    maneuver_names = ("curve", "swerve", "lane_change_speed_up", "gentle_turn", "slow_down", "speed_up")

    def sample_states(self, n: int, g: torch.Generator) -> Tensor:
        v0 = _uniform((n,), g, *self.v_range)
        a0 = (self.a0_std * _randn((n,), g)).clamp(-self.a0_clip, self.a0_clip)
        a0 = torch.minimum(a0, (v0 - 0.5) / (HIST * DT))
        w0 = (self.w0_std * _randn((n,), g)).clamp(-self.w0_clip, self.w0_clip)
        return torch.stack([v0, a0, w0], dim=-1)

    def history(self, states: Tensor) -> Tensor:
        v0, a0, w0 = states.unbind(-1)
        k = HIST * FINE
        t = -FS * torch.arange(0, k + 1, device=states.device, dtype=states.dtype)
        v = (v0[:, None] + a0[:, None] * t[None, :]).clamp_min(0.0)
        psi = w0[:, None] * t[None, :]
        back = -integrate(v, psi)
        frames = torch.flip(back[:, FINE - 1 :: FINE], dims=[1])
        origin = torch.zeros(states.shape[0], 1, 2, device=states.device, dtype=states.dtype)
        return torch.cat([frames, origin], dim=1)

    def sample_futures(self, states: Tensor, g: torch.Generator) -> tuple[Tensor, Tensor]:
        n = states.shape[0]
        dev, dt = states.device, states.dtype
        v0, a0, w0 = (s[:, None] for s in states.unbind(-1))
        K = HORIZON * FINE
        t = (FS * torch.arange(0, K + 1, device=dev, dtype=dt))[None, :]

        v = v0 + a0 * self.tau_a * (1.0 - torch.exp(-t / self.tau_a))
        psi = w0 * self.tau_w * (1.0 - torch.exp(-t / self.tau_w))

        probs = torch.tensor(self.maneuver_probs, device=dev, dtype=dt)
        m = torch.searchsorted(torch.cumsum(probs, 0), _rand((n,), g), right=True).clamp(max=probs.numel() - 1)
        sign = torch.where(_rand((n,), g) < 0.5, -1.0, 1.0).to(dt)[:, None]

        ramp = 1.0 - torch.exp(-t / 0.4)
        noise_v = torch.zeros_like(v)
        noise_p = torch.zeros_like(v)
        for _ in range(2):
            fv = _uniform((n, 1), g, 0.08, 0.35)
            fp = _uniform((n, 1), g, 0.08, 0.35)
            noise_v = noise_v + 0.15 * _randn((n, 1), g) * torch.sin(2 * math.pi * fv * t + _uniform((n, 1), g, 0, 2 * math.pi))
            noise_p = noise_p + 0.006 * _randn((n, 1), g) * torch.sin(2 * math.pi * fp * t + _uniform((n, 1), g, 0, 2 * math.pi))
        v = v + ramp * noise_v
        psi = psi + ramp * noise_p
        vbar = v0.clamp_min(2.0)

        # 0: steady curve (yaw rate ramps in, then stays)
        ts = _uniform((n, 1), g, 0.0, 3.0)
        d = _uniform((n, 1), g, 1.0, 2.5)
        c = _uniform((n, 1), g, 0.02, 0.07)
        psi = torch.where((m == 0)[:, None], psi + sign * c * d * int_smoothstep((t - ts) / d), psi)

        # 1: swerve (full sine of heading -> lateral nudge and return)
        ts = _uniform((n, 1), g, 0.0, 3.0)
        d = _uniform((n, 1), g, 3.0, 6.0)
        peak = _uniform((n, 1), g, 1.0, 2.2)
        psi_m = torch.asin((math.pi * peak / (vbar * d)).clamp(0.0, 0.5))
        psi = torch.where((m == 1)[:, None], psi + sign * psi_m * full_sine((t - ts) / d), psi)

        # 2: lane change with speed-up
        ts = _uniform((n, 1), g, 0.0, 3.0)
        d = _uniform((n, 1), g, 2.5, 4.5)
        lat = _uniform((n, 1), g, 2.4, 3.4)
        dv = _uniform((n, 1), g, 0.5, 3.0)
        psi_max = torch.asin((math.pi * lat / (2.0 * vbar * d)).clamp(0.0, 0.5))
        u = (t - ts) / d
        is_lc = (m == 2)[:, None]
        psi = torch.where(is_lc, psi + sign * psi_max * bump(u), psi)
        v = torch.where(is_lc, v + dv * smoothstep(u), v)

        # 3: gentle turn / fork
        ts = _uniform((n, 1), g, 0.5, 4.0)
        d = _uniform((n, 1), g, 2.0, 5.0)
        dpsi = torch.deg2rad(_uniform((n, 1), g, 15.0, 45.0))
        psi = torch.where((m == 3)[:, None], psi + sign * dpsi * smoothstep((t - ts) / d), psi)

        # 4: slow down (never to a full stop)
        ts = _uniform((n, 1), g, 0.0, 4.0)
        d = _uniform((n, 1), g, 2.0, 5.0)
        dv = torch.minimum(_uniform((n, 1), g, 2.0, 7.0), (v0 - 1.0).clamp_min(0.0))
        v = torch.where((m == 4)[:, None], v - dv * smoothstep((t - ts) / d), v)

        # 5: speed up
        ts = _uniform((n, 1), g, 0.0, 4.0)
        d = _uniform((n, 1), g, 2.0, 5.0)
        dv = _uniform((n, 1), g, 1.0, 5.0)
        v = torch.where((m == 5)[:, None], v + dv * smoothstep((t - ts) / d), v)

        v = v.clamp(0.0, self.v_max)
        pos = integrate(v, psi)
        return pos[:, FINE - 1 :: FINE], m

    def sample_conditional(self, state, g, accept, n_target, chunk=100_000, max_draws=3_000_000):
        kept, total, draws = [], 0, 0
        while total < n_target and draws < max_draws:
            fut, _ = self.sample_futures(state.expand(chunk, -1), g)
            sel = fut[accept(fut)]
            kept.append(sel)
            total += int(sel.shape[0])
            draws += chunk
        out = torch.cat(kept, 0) if kept else state.new_zeros(0, HORIZON, 2)
        return out[:n_target], draws


def path_points(fut: Tensor, sub: int = 5) -> Tensor:
    origin = torch.zeros(fut.shape[0], 1, 2, device=fut.device, dtype=fut.dtype)
    full = torch.cat([origin, fut], dim=1)
    a, b = full[:, :-1], full[:, 1:]
    alphas = torch.arange(sub, device=fut.device, dtype=fut.dtype) / sub
    pts = a[:, :, None, :] + alphas[None, None, :, None] * (b - a)[:, :, None, :]
    return torch.cat([pts.flatten(1, 2), full[:, -1:]], dim=1)


def collides(fut: Tensor, center: Tensor, radius: float) -> Tensor:
    d = (path_points(fut) - center.view(1, 1, 2)).norm(dim=-1).min(dim=1).values
    return d < radius


def make_world() -> HiddenWorld:
    return HiddenWorld()
