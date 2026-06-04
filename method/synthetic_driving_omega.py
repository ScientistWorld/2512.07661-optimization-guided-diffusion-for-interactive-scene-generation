"""Synthetic multi-agent driving OMEGA reproduction.

This is a compact scaled experiment for the paper's main algorithmic path:
a DDPM generates multi-agent scene tensors, and OMEGA re-anchors each reverse
transition by optimizing the predicted clean anchor inside a KL-equivalent
trust region. The synthetic setting keeps the paper's state semantics and
structural objectives while avoiding unavailable Nexus/nuPlan assets.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Mapping, Optional

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from data.synthetic_driving import (
    DT,
    ROAD_HALF_WIDTH,
    denormalize_scene,
    goal_from_scene,
    normalize_scene,
    sample_batch,
)


@dataclass
class DrivingConfig:
    seed: int = 4
    train_steps: int = 3500
    batch_size: int = 384
    lr: float = 2e-3
    diffusion_steps: int = 96
    agents: int = 2
    horizon: int = 8
    history_frames: int = 2
    hidden_dim: int = 384
    time_dim: int = 48
    samples: int = 1024
    beta_start: float = 1e-4
    beta_end: float = 2e-2
    warmup_fraction: float = 0.55
    guidance_steps: int = 10
    guidance_step_size: float = 0.025
    guidance_scale: float = 1.0
    kappa: float = 2.5
    goal_weight: float = 3.0
    single_agent_weight: float = 3.0
    interaction_weight: float = 2.0
    device: str = "cpu"


class TimeEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        half = dim // 2
        freqs = torch.exp(
            -math.log(10_000.0) * torch.arange(half, dtype=torch.float32) / max(half - 1, 1)
        )
        self.register_buffer("freqs", freqs)
        self.dim = dim

    def forward(self, t: Tensor) -> Tensor:
        args = t.float()[:, None] * self.freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if emb.shape[-1] < self.dim:
            emb = F.pad(emb, (0, self.dim - emb.shape[-1]))
        return emb


class SceneDenoiser(nn.Module):
    def __init__(self, scene_dim: int, hidden_dim: int, time_dim: int) -> None:
        super().__init__()
        self.time_embedding = TimeEmbedding(time_dim)
        self.net = nn.Sequential(
            nn.Linear(scene_dim + time_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, scene_dim),
        )

    def forward(self, x_t: Tensor, t: Tensor) -> Tensor:
        flat = x_t.flatten(1)
        return self.net(torch.cat([flat, self.time_embedding(t)], dim=-1)).view_as(x_t)


class DDPMSchedule:
    def __init__(self, steps: int, beta_start: float, beta_end: float, device: torch.device) -> None:
        self.steps = steps
        self.betas = torch.linspace(beta_start, beta_end, steps, device=device)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)
        self.alpha_bars_prev = torch.cat([torch.ones(1, device=device), self.alpha_bars[:-1]])
        self.posterior_variance = (
            self.betas * (1.0 - self.alpha_bars_prev) / (1.0 - self.alpha_bars)
        ).clamp_min(1e-20)

    def q_sample(self, x0: Tensor, t: Tensor, noise: Tensor) -> Tensor:
        alpha_bar = self.alpha_bars[t].view(-1, 1, 1, 1)
        return alpha_bar.sqrt() * x0 + (1.0 - alpha_bar).sqrt() * noise

    def coefficients(self, step: int) -> tuple[Tensor, Tensor, Tensor]:
        beta = self.betas[step]
        alpha = self.alphas[step]
        alpha_bar = self.alpha_bars[step]
        alpha_bar_prev = self.alpha_bars_prev[step]
        a_t = beta * alpha_bar_prev.sqrt() / (1.0 - alpha_bar)
        c_t = alpha.sqrt() * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar)
        sigma_t = self.posterior_variance[step].sqrt()
        return a_t, c_t, sigma_t


def train_ddpm(config: DrivingConfig) -> tuple[SceneDenoiser, DDPMSchedule, list[float]]:
    torch.manual_seed(config.seed)
    device = torch.device(config.device)
    scene_dim = config.agents * config.horizon * 4
    model = SceneDenoiser(scene_dim, config.hidden_dim, config.time_dim).to(device)
    schedule = DDPMSchedule(config.diffusion_steps, config.beta_start, config.beta_end, device)
    opt = torch.optim.AdamW(model.parameters(), lr=config.lr)
    losses: list[float] = []

    model.train()
    for _ in range(config.train_steps):
        x0 = normalize_scene(sample_batch(config.batch_size, config.agents, config.horizon, device))
        t = torch.randint(0, config.diffusion_steps, (config.batch_size,), device=device)
        noise = torch.randn_like(x0)
        loss = F.mse_loss(model(schedule.q_sample(x0, t, noise), t), noise)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().cpu()))
    return model, schedule, losses


def predict_x0(model: SceneDenoiser, schedule: DDPMSchedule, x_t: Tensor, step: int) -> Tensor:
    t = torch.full((x_t.shape[0],), step, dtype=torch.long, device=x_t.device)
    eps = model(x_t, t)
    alpha_bar = schedule.alpha_bars[step]
    return (x_t - (1.0 - alpha_bar).sqrt() * eps) / alpha_bar.sqrt()


def _kinematic_cost(scene: Tensor, time_weights: Tensor) -> Tensor:
    pos = scene[:, :, :, :2]
    speed = scene[:, :, :, 2].clamp(0.0, 14.0)
    heading = scene[:, :, :, 3]
    pred_delta = torch.stack([speed[:, :, :-1] * heading[:, :, :-1].cos(), speed[:, :, :-1] * heading[:, :, :-1].sin()], dim=-1) * DT
    residual = pos[:, :, 1:] - pos[:, :, :-1] - pred_delta
    weights = time_weights[1:].view(1, 1, -1)
    return (residual.square().sum(dim=-1) * weights).mean(dim=(1, 2))


def _smoothness_cost(scene: Tensor, time_weights: Tensor) -> Tensor:
    speed = scene[:, :, :, 2]
    heading = scene[:, :, :, 3]
    accel = (speed[:, :, 1:] - speed[:, :, :-1]) / DT
    yaw = heading[:, :, 1:] - heading[:, :, :-1]
    weights = time_weights[1:].view(1, 1, -1)
    cost = (0.04 * accel.square() + 0.6 * yaw.square()) * weights
    if accel.shape[-1] > 1:
        jerk = accel[:, :, 1:] - accel[:, :, :-1]
        cost = cost.mean(dim=(1, 2)) + 0.02 * (jerk.square() * time_weights[2:].view(1, 1, -1)).mean(dim=(1, 2))
    else:
        cost = cost.mean(dim=(1, 2))
    return cost


def _road_cost(scene: Tensor, time_weights: Tensor) -> Tensor:
    y = scene[:, :, :, 1]
    lane_dist = torch.minimum((y - 1.8).abs(), (y + 1.8).abs())
    offroad = F.softplus(4.0 * (y.abs() - ROAD_HALF_WIDTH)).square()
    weights = time_weights.view(1, 1, -1)
    return ((0.08 * lane_dist.square() + 8.0 * offroad) * weights).mean(dim=(1, 2))


def _state_bounds_cost(scene: Tensor, time_weights: Tensor) -> Tensor:
    speed = scene[:, :, :, 2]
    heading = scene[:, :, :, 3]
    speed_cost = F.softplus(2.0 * (1.0 - speed)).square() + F.softplus(2.0 * (speed - 12.5)).square()
    heading_cost = F.softplus(5.0 * (heading.abs() - 0.55)).square()
    weights = time_weights.view(1, 1, -1)
    return ((0.15 * speed_cost + 0.3 * heading_cost) * weights).mean(dim=(1, 2))


def _collision_cost(scene: Tensor, time_weights: Tensor) -> Tensor:
    pos = scene[:, :, :, :2].permute(0, 2, 1, 3)
    distances = torch.cdist(pos.reshape(-1, pos.shape[2], 2), pos.reshape(-1, pos.shape[2], 2))
    eye = torch.eye(pos.shape[2], dtype=torch.bool, device=scene.device).view(1, pos.shape[2], pos.shape[2])
    pair = F.relu(2.6 - distances.masked_fill(eye, 99.0)).square().mean(dim=(1, 2))
    return (pair.view(scene.shape[0], scene.shape[2]) * time_weights.view(1, -1)).mean(dim=1)


def _goal_cost(scene: Tensor, goals: Tensor) -> Tensor:
    terminal = scene[:, 0, -1, :2]
    return ((terminal - goals) ** 2).sum(dim=-1) / 25.0


def omega_reward(scene_norm: Tensor, goals: Tensor, config: DrivingConfig, phase: str, frontier: int) -> Tensor:
    scene = denormalize_scene(scene_norm)
    weights = torch.full((scene.shape[2],), 0.25, dtype=scene.dtype, device=scene.device)
    if phase == "warmup":
        weights[:] = 1.0
    else:
        weights[: frontier + 1] = 1.0

    single_agent = (
        _kinematic_cost(scene, weights)
        + _smoothness_cost(scene, weights)
        + _road_cost(scene, weights)
        + _state_bounds_cost(scene, weights)
    )
    cost = (
        config.single_agent_weight * single_agent
        + config.goal_weight * _goal_cost(scene, goals)
        + config.interaction_weight * _collision_cost(scene, weights)
    )
    return -cost


def reanchor_omega(
    x0_tilde: Tensor,
    goals: Tensor,
    a_t: Tensor,
    sigma_t: Tensor,
    config: DrivingConfig,
    phase: str,
    frontier: int,
    optimize_mask: Tensor,
) -> tuple[Tensor, Tensor]:
    """Solve the paper's KL-bounded clean-anchor optimization approximately."""

    original = x0_tilde.detach()
    x = original.clone()
    curvature = (a_t.square() / sigma_t.square().clamp_min(1e-20)).detach()
    radius = (math.sqrt(2.0 * config.kappa) * sigma_t / a_t.abs().clamp_min(1e-12)).detach()

    for _ in range(config.guidance_steps):
        x = x.detach().requires_grad_(True)
        reward = omega_reward(x, goals, config, phase, frontier)
        grad_reward = torch.autograd.grad(reward.sum(), x)[0]
        grad_reward = grad_reward * optimize_mask
        grad_kl = curvature * (x.detach() - original) * optimize_mask
        x = x.detach() + config.guidance_step_size * (
            config.guidance_scale * grad_reward - grad_kl
        )
        delta = (x - original) * optimize_mask
        flat_norm = delta.flatten(1).norm(dim=1).view(-1, 1, 1, 1).clamp_min(1e-12)
        x = original + delta * torch.minimum(torch.ones_like(flat_norm), radius / flat_norm)

    kl = (a_t.square() / (2.0 * sigma_t.square().clamp_min(1e-20))) * (
        (x - original).flatten(1).square().sum(dim=1)
    )
    return x.detach(), kl.detach()


def sample(
    model: SceneDenoiser,
    schedule: DDPMSchedule,
    config: DrivingConfig,
    mode: str,
) -> tuple[Tensor, Mapping[str, Tensor]]:
    if mode not in {"standard_ddpm", "omega"}:
        raise ValueError(f"unknown mode: {mode}")

    device = next(model.parameters()).device
    torch.manual_seed(config.seed + 100)
    init_reference = sample_batch(config.samples, config.agents, config.horizon, device)
    goals = goal_from_scene(init_reference, 0)
    condition_clean = normalize_scene(init_reference)
    history_frames = max(1, min(config.history_frames, config.horizon))
    optimize_mask = torch.ones(1, config.agents, config.horizon, 4, device=device)
    optimize_mask[:, :, :history_frames, :] = 0.0
    x_t = torch.randn(config.samples, config.agents, config.horizon, 4, device=device)
    t_terminal = torch.full((config.samples,), config.diffusion_steps - 1, dtype=torch.long, device=device)
    x_t[:, :, :history_frames, :] = schedule.q_sample(
        condition_clean[:, :, :history_frames, :],
        t_terminal,
        torch.randn_like(condition_clean[:, :, :history_frames, :]),
    )
    rolling_start = max(1, int(config.diffusion_steps * config.warmup_fraction))
    kl_values: list[Tensor] = []

    model.eval()
    for step in reversed(range(config.diffusion_steps)):
        with torch.no_grad():
            x0_tilde = predict_x0(model, schedule, x_t, step)
        a_t, c_t, sigma_t = schedule.coefficients(step)
        if mode == "omega":
            phase = "warmup" if step >= rolling_start else "rolling"
            if phase == "warmup":
                frontier = config.horizon - 1
            else:
                frontier = min(config.horizon - 1, int((rolling_start - step) / rolling_start * config.horizon))
            x0_anchor, kl = reanchor_omega(
                x0_tilde,
                goals,
                a_t,
                sigma_t,
                config,
                phase,
                frontier,
                optimize_mask,
            )
            kl_values.append(kl.cpu())
        else:
            x0_anchor = x0_tilde

        x0_anchor = x0_anchor.clone()
        x0_anchor[:, :, :history_frames, :] = condition_clean[:, :, :history_frames, :]
        z = torch.randn_like(x_t) if step > 0 else torch.zeros_like(x_t)
        x_t = a_t * x0_anchor + c_t * x_t + sigma_t * z
        if step > 0:
            t_prev = torch.full((config.samples,), step - 1, dtype=torch.long, device=device)
            x_t[:, :, :history_frames, :] = schedule.q_sample(
                condition_clean[:, :, :history_frames, :],
                t_prev,
                torch.randn_like(condition_clean[:, :, :history_frames, :]),
            )
        else:
            x_t[:, :, :history_frames, :] = condition_clean[:, :, :history_frames, :]

    samples = denormalize_scene(x_t.detach()).cpu()
    diagnostics: Dict[str, Tensor] = {
        "goals": goals.detach().cpu(),
        "init_reference": init_reference.detach().cpu(),
    }
    if kl_values:
        diagnostics["omega_step_kl_mean"] = torch.stack(kl_values).mean(dim=1)
    return samples, diagnostics


def save_artifacts(
    output_dir: Path,
    config: DrivingConfig,
    losses: list[float],
    samples: Mapping[str, Tensor],
    diagnostics: Mapping[str, Tensor],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    arrays: Dict[str, np.ndarray] = {
        "train_losses": np.asarray(losses, dtype=np.float32),
        "dt": np.asarray(DT, dtype=np.float32),
        "road_half_width": np.asarray(ROAD_HALF_WIDTH, dtype=np.float32),
    }
    for name, value in samples.items():
        arrays[f"{name}_samples"] = value.numpy().astype(np.float32)
    for name, value in diagnostics.items():
        arrays[name] = value.numpy().astype(np.float32)
    np.savez_compressed(output_dir / "samples.npz", **arrays)
    metadata = {
        "paper_setting": "Scaled synthetic multi-agent driving OMEGA with KL re-anchoring and Warmup/Rolling-Zero phases",
        "config": asdict(config),
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def save_model(path: Optional[Path], model: SceneDenoiser, config: DrivingConfig) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": asdict(config)}, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-out", type=Path)
    for field_name, field_def in DrivingConfig.__dataclass_fields__.items():
        value = field_def.default
        arg = "--" + field_name.replace("_", "-")
        if isinstance(value, int):
            parser.add_argument(arg, type=int, default=value)
        elif isinstance(value, float):
            parser.add_argument(arg, type=float, default=value)
        elif isinstance(value, str):
            parser.add_argument(arg, type=str, default=value)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = DrivingConfig(
        **{
            name: getattr(args, name)
            for name in DrivingConfig.__dataclass_fields__
            if hasattr(args, name)
        }
    )
    model, schedule, losses = train_ddpm(config)
    save_model(args.checkpoint_out, model, config)
    samples: Dict[str, Tensor] = {}
    diagnostics: Dict[str, Tensor] = {}
    for mode in ("standard_ddpm", "omega"):
        mode_samples, mode_diag = sample(model, schedule, config, mode)
        samples[mode] = mode_samples
        for key, value in mode_diag.items():
            diagnostics[key] = value
    save_artifacts(args.output_dir, config, losses, samples, diagnostics)


if __name__ == "__main__":
    main()
