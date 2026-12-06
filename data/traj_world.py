"""Visible (train-split) procedural world of single-vehicle trajectories.

Scenes follow the paper's driving formulation scaled down to one agent:
a vehicle has observed history over the last 2 s (frames every 0.5 s) and the
generator must produce its next 8 s (16 frames).  The future is drawn from a
mixture of manoeuvres (cruise, speed change, stop, turn, lane change) with
smooth speed and heading profiles plus small smooth noise.

The future depends on the history only through the current state
``(v0, a0, w0)`` (speed, acceleration, yaw rate at t = 0), which the history
determines exactly.  This makes the true conditional distribution
``p(future | history)`` exactly sampleable, which the train evaluator uses as
ground truth.

Frame convention: the current position is the origin and the current heading
is +x.  All units are metres, seconds and radians.

This module is the TRAIN world only.  The hidden test split uses a different
world with a different manoeuvre repertoire that is not part of this
repository's visible code.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

DT = 0.5          # seconds between frames
HIST = 4          # past frames before the current one (t = -2.0 .. -0.5)
HORIZON = 16      # future frames (t = 0.5 .. 8.0)
FINE = 5          # integration sub-steps per frame
FS = DT / FINE    # fine integration step


def _rand(shape, g: torch.Generator) -> Tensor:
    return torch.rand(shape, generator=g, device=g.device)


def _randn(shape, g: torch.Generator) -> Tensor:
    return torch.randn(shape, generator=g, device=g.device)


def _uniform(shape, g, lo: float, hi: float) -> Tensor:
    return lo + (hi - lo) * _rand(shape, g)


def smoothstep(u: Tensor) -> Tensor:
    u = u.clamp(0.0, 1.0)
    return 0.5 - 0.5 * torch.cos(math.pi * u)


def bump(u: Tensor) -> Tensor:
    inside = (u > 0.0) & (u < 1.0)
    return torch.where(inside, torch.sin(math.pi * u.clamp(0.0, 1.0)), torch.zeros_like(u))


def integrate(v: Tensor, psi: Tensor) -> Tensor:
    """Trapezoid integration of speed/heading on the fine grid.

    ``v`` and ``psi`` are ``[n, K+1]`` with index 0 at t = 0.  Returns
    positions ``[n, K, 2]`` at fine times 1..K.
    """
    ux, uy = torch.cos(psi), torch.sin(psi)
    vx, vy = v * ux, v * uy
    dx = 0.5 * FS * (vx[:, :-1] + vx[:, 1:])
    dy = 0.5 * FS * (vy[:, :-1] + vy[:, 1:])
    return torch.stack([dx.cumsum(1), dy.cumsum(1)], dim=-1)


class TrainWorld:
    """Urban manoeuvre mixture used for the visible train split."""

    name = "train_urban"
    v_range = (3.0, 15.0)
    a0_std, a0_clip = 0.5, 1.5
    w0_std, w0_clip = 0.04, 0.12
    tau_a = 1.5
    tau_w = 1.5
    v_max = 22.0
    # cruise, speed change, stop, turn, lane change
    maneuver_probs = (0.20, 0.20, 0.10, 0.20, 0.30)
    maneuver_names = ("cruise", "speed_change", "stop", "turn", "lane_change")

    # ------------------------------------------------------------------ state
    def sample_states(self, n: int, g: torch.Generator) -> Tensor:
        v0 = _uniform((n,), g, *self.v_range)
        a0 = (self.a0_std * _randn((n,), g)).clamp(-self.a0_clip, self.a0_clip)
        a0 = torch.minimum(a0, (v0 - 0.5) / (HIST * DT))  # speed at t=-2 stays >= 0.5
        w0 = (self.w0_std * _randn((n,), g)).clamp(-self.w0_clip, self.w0_clip)
        return torch.stack([v0, a0, w0], dim=-1)

    # ---------------------------------------------------------------- history
    def history(self, states: Tensor) -> Tensor:
        """Past frames plus the current origin, ``[n, HIST+1, 2]`` oldest first."""
        v0, a0, w0 = states.unbind(-1)
        k = HIST * FINE
        t = -FS * torch.arange(0, k + 1, device=states.device, dtype=states.dtype)
        v = (v0[:, None] + a0[:, None] * t[None, :]).clamp_min(0.0)
        psi = w0[:, None] * t[None, :]
        # integrating "backwards": positions at t = -0.1 .. -2.0 relative to origin
        steps = integrate(v, psi)  # cumulative displacement along increasing |t|
        back = -steps  # moving backwards in time
        frames = back[:, FINE - 1 :: FINE]  # t = -0.5, -1.0, -1.5, -2.0
        frames = torch.flip(frames, dims=[1])  # oldest first
        origin = torch.zeros(states.shape[0], 1, 2, device=states.device, dtype=states.dtype)
        return torch.cat([frames, origin], dim=1)

    # ----------------------------------------------------------------- future
    def sample_futures(self, states: Tensor, g: torch.Generator) -> tuple[Tensor, Tensor]:
        """Sample one future per state.  Returns ``([n, HORIZON, 2], maneuver_id[n])``."""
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

        # smooth noise, ramped in so that the state at t = 0 is unchanged
        ramp = 1.0 - torch.exp(-t / 0.5)
        noise_v = torch.zeros_like(v)
        noise_p = torch.zeros_like(v)
        for _ in range(2):
            fv = _uniform((n, 1), g, 0.05, 0.25)
            fp = _uniform((n, 1), g, 0.05, 0.25)
            noise_v = noise_v + 0.12 * _randn((n, 1), g) * torch.sin(2 * math.pi * fv * t + _uniform((n, 1), g, 0, 2 * math.pi))
            noise_p = noise_p + 0.008 * _randn((n, 1), g) * torch.sin(2 * math.pi * fp * t + _uniform((n, 1), g, 0, 2 * math.pi))
        v = v + ramp * noise_v
        psi = psi + ramp * noise_p

        # 1: speed change
        ts = _uniform((n, 1), g, 0.0, 4.0)
        d = _uniform((n, 1), g, 1.5, 4.0)
        dv = _uniform((n, 1), g, -5.0, 4.0)
        v = torch.where((m == 1)[:, None], v + dv * smoothstep((t - ts) / d), v)

        # 2: stop
        ts = _uniform((n, 1), g, 0.0, 3.0)
        d = _uniform((n, 1), g, 2.0, 5.0)
        v = torch.where((m == 2)[:, None], v * (1.0 - smoothstep((t - ts) / d)), v)

        # 3: turn (heading change with slow-down through the turn)
        ts = _uniform((n, 1), g, 0.5, 4.0)
        d = _uniform((n, 1), g, 2.0, 4.0)
        dpsi = torch.deg2rad(_uniform((n, 1), g, 50.0, 95.0))
        u = (t - ts) / d
        is_turn = (m == 3)[:, None]
        psi = torch.where(is_turn, psi + sign * dpsi * smoothstep(u), psi)
        v = torch.where(is_turn, v * (1.0 - 0.3 * bump(u)), v)

        # 4: lane change (sinusoidal heading bump -> lateral offset ~ L)
        ts = _uniform((n, 1), g, 0.0, 3.0)
        d = _uniform((n, 1), g, 3.0, 5.0)
        lat = _uniform((n, 1), g, 2.8, 4.0)
        vbar = v0.clamp_min(2.0)
        psi_max = torch.asin((math.pi * lat / (2.0 * vbar * d)).clamp(0.0, 0.6))
        psi = torch.where((m == 4)[:, None], psi + sign * psi_max * bump((t - ts) / d), psi)

        v = v.clamp(0.0, self.v_max)
        pos = integrate(v, psi)
        frames = pos[:, FINE - 1 :: FINE]
        return frames, m

    # ------------------------------------------------------- conditional GT
    def sample_conditional(
        self,
        state: Tensor,
        g: torch.Generator,
        accept,
        n_target: int,
        chunk: int = 100_000,
        max_draws: int = 3_000_000,
    ) -> tuple[Tensor, int]:
        """Rejection-sample futures for one state that satisfy ``accept``."""
        kept: list[Tensor] = []
        total, draws = 0, 0
        while total < n_target and draws < max_draws:
            fut, _ = self.sample_futures(state.expand(chunk, -1), g)
            ok = accept(fut)
            sel = fut[ok]
            kept.append(sel)
            total += int(sel.shape[0])
            draws += chunk
        out = torch.cat(kept, 0) if kept else state.new_zeros(0, HORIZON, 2)
        return out[:n_target], draws


def path_points(fut: Tensor, sub: int = 5) -> Tensor:
    """Points along the piecewise-linear path from the origin through all frames.

    ``fut`` is ``[n, T, 2]``; returns ``[n, T * sub + 1, 2]``.
    """
    origin = torch.zeros(fut.shape[0], 1, 2, device=fut.device, dtype=fut.dtype)
    full = torch.cat([origin, fut], dim=1)
    a, b = full[:, :-1], full[:, 1:]
    alphas = torch.arange(sub, device=fut.device, dtype=fut.dtype) / sub
    pts = a[:, :, None, :] + alphas[None, None, :, None] * (b - a)[:, :, None, :]
    return torch.cat([pts.flatten(1, 2), full[:, -1:]], dim=1)


def collides(fut: Tensor, center: Tensor, radius: float) -> Tensor:
    d = (path_points(fut) - center.view(1, 1, 2)).norm(dim=-1).min(dim=1).values
    return d < radius


def make_world() -> TrainWorld:
    return TrainWorld()
