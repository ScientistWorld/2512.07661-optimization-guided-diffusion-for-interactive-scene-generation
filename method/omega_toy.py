"""Small 2D DDPM and OMEGA re-anchoring toy experiment.

This implements Appendix B's controlled setting: a lightweight MLP DDPM is
trained on a five-Gaussian target, then sampled with three reverse regimes:
standard DDPM, objective-guided re-anchoring without a KL constraint, and
KL-constrained OMEGA re-anchoring.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass
class ToyConfig:
    seed: int = 0
    train_steps: int = 4000
    batch_size: int = 512
    lr: float = 2e-3
    diffusion_steps: int = 100
    hidden_dim: int = 128
    time_dim: int = 32
    samples: int = 2048
    target_std: float = 0.16
    beta_start: float = 1e-4
    beta_end: float = 2e-2
    guidance_x: float = 2.9
    guidance_y: float = 1.45
    guidance_scale: float = 0.35
    guidance_steps: int = 4
    objective_step_size: float = 0.7
    kappa: float = 0.035
    device: str = "cpu"


def five_gaussian_centers(device: torch.device | str = "cpu") -> Tensor:
    """Five separated modes in a simple geometric layout."""
    return torch.tensor(
        [[-2.0, 0.0], [0.0, 2.0], [2.0, 0.0], [0.0, -2.0], [0.0, 0.0]],
        dtype=torch.float32,
        device=device,
    )


def sample_five_gaussians(batch_size: int, std: float, device: torch.device) -> Tensor:
    centers = five_gaussian_centers(device)
    ids = torch.randint(0, centers.shape[0], (batch_size,), device=device)
    return centers[ids] + std * torch.randn(batch_size, 2, device=device)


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


class EpsilonMLP(nn.Module):
    """Lightweight MLP denoiser predicting DDPM noise epsilon_theta(x_t, t)."""

    def __init__(self, hidden_dim: int = 128, time_dim: int = 32) -> None:
        super().__init__()
        self.time_embedding = TimeEmbedding(time_dim)
        self.net = nn.Sequential(
            nn.Linear(2 + time_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, x_t: Tensor, t: Tensor) -> Tensor:
        return self.net(torch.cat([x_t, self.time_embedding(t)], dim=-1))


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
        alpha_bar = self.alpha_bars[t].view(-1, 1)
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


def train_ddpm(config: ToyConfig) -> tuple[EpsilonMLP, DDPMSchedule, list[float]]:
    torch.manual_seed(config.seed)
    device = torch.device(config.device)
    model = EpsilonMLP(config.hidden_dim, config.time_dim).to(device)
    schedule = DDPMSchedule(
        config.diffusion_steps, config.beta_start, config.beta_end, device
    )
    opt = torch.optim.AdamW(model.parameters(), lr=config.lr)
    losses: list[float] = []

    model.train()
    for _ in range(config.train_steps):
        x0 = sample_five_gaussians(config.batch_size, config.target_std, device)
        t = torch.randint(0, config.diffusion_steps, (config.batch_size,), device=device)
        noise = torch.randn_like(x0)
        x_t = schedule.q_sample(x0, t, noise)
        loss = F.mse_loss(model(x_t, t), noise)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().cpu()))

    return model, schedule, losses


def predict_x0(model: EpsilonMLP, schedule: DDPMSchedule, x_t: Tensor, t_index: int) -> Tensor:
    t = torch.full((x_t.shape[0],), t_index, dtype=torch.long, device=x_t.device)
    eps = model(x_t, t)
    alpha_bar = schedule.alpha_bars[t_index]
    return (x_t - (1.0 - alpha_bar).sqrt() * eps) / alpha_bar.sqrt()


def reward(x: Tensor, guidance_point: Tensor) -> Tensor:
    return -0.5 * ((x - guidance_point) ** 2).sum(dim=-1)


def reanchor_objective_only(
    x0_tilde: Tensor,
    guidance_point: Tensor,
    guidance_scale: float,
    step_size: float,
    steps: int,
) -> Tensor:
    """Maximize only R(x), intentionally omitting the paper's KL trust region."""
    x = x0_tilde.detach()
    for _ in range(steps):
        x = x + step_size * guidance_scale * (guidance_point - x)
    return x


def reanchor_omega(
    x0_tilde: Tensor,
    guidance_point: Tensor,
    a_t: Tensor,
    sigma_t: Tensor,
    guidance_scale: float,
    kappa: float,
    step_size: float,
    steps: int,
) -> tuple[Tensor, Tensor]:
    """KL-constrained OMEGA anchor update using the Euclidean form of Eq. A9."""
    x = x0_tilde.detach()
    curvature = (a_t.square() / sigma_t.square().clamp_min(1e-20)).detach()
    radius = (math.sqrt(2.0 * kappa) * sigma_t / a_t.abs().clamp_min(1e-12)).detach()

    for _ in range(steps):
        grad_reward = guidance_point - x
        grad_kl = curvature * (x - x0_tilde)
        x = x + step_size * (guidance_scale * grad_reward - grad_kl)
        delta = x - x0_tilde
        norm = delta.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        x = x0_tilde + delta * torch.minimum(torch.ones_like(norm), radius / norm)

    kl = (a_t.square() / (2.0 * sigma_t.square().clamp_min(1e-20))) * ((x - x0_tilde) ** 2).sum(dim=-1)
    return x, kl


@torch.no_grad()
def sample(
    model: EpsilonMLP,
    schedule: DDPMSchedule,
    config: ToyConfig,
    mode: str,
) -> tuple[Tensor, Dict[str, Tensor]]:
    if mode not in {"ddpm", "objective", "omega"}:
        raise ValueError(f"unknown sampling mode: {mode}")

    device = next(model.parameters()).device
    x_t = torch.randn(config.samples, 2, device=device)
    guidance_point = torch.tensor(
        [config.guidance_x, config.guidance_y], dtype=torch.float32, device=device
    )
    trace_steps = {schedule.steps - 1, (3 * schedule.steps) // 4, schedule.steps // 2, schedule.steps // 4, 0}
    traces: Dict[str, list[Tensor]] = {"x_t": [], "x0_anchor": [], "kl": []}

    model.eval()
    for step in reversed(range(schedule.steps)):
        x0_tilde = predict_x0(model, schedule, x_t, step)
        a_t, c_t, sigma_t = schedule.coefficients(step)
        kl = torch.zeros(config.samples, device=device)

        if mode == "objective":
            x0_anchor = reanchor_objective_only(
                x0_tilde,
                guidance_point,
                config.guidance_scale,
                config.objective_step_size,
                config.guidance_steps,
            )
        elif mode == "omega":
            x0_anchor, kl = reanchor_omega(
                x0_tilde,
                guidance_point,
                a_t,
                sigma_t,
                config.guidance_scale,
                config.kappa,
                config.objective_step_size,
                config.guidance_steps,
            )
        else:
            x0_anchor = x0_tilde

        if step in trace_steps:
            traces["x_t"].append(x_t.detach().cpu())
            traces["x0_anchor"].append(x0_anchor.detach().cpu())
            traces["kl"].append(kl.detach().cpu())

        z = torch.randn_like(x_t) if step > 0 else torch.zeros_like(x_t)
        x_t = a_t * x0_anchor + c_t * x_t + sigma_t * z

    packed = {name: torch.stack(values) for name, values in traces.items()}
    packed["trace_step"] = torch.tensor(sorted(trace_steps, reverse=True), dtype=torch.long)
    return x_t.detach().cpu(), packed


def summarize(samples: Tensor, config: ToyConfig) -> Mapping[str, float | list[float]]:
    centers = five_gaussian_centers("cpu")
    guidance = torch.tensor([config.guidance_x, config.guidance_y])
    dists = torch.cdist(samples, centers)
    nearest = dists.argmin(dim=1)
    counts = torch.bincount(nearest, minlength=centers.shape[0]).float()
    min_dist = dists.min(dim=1).values
    return {
        "mean": samples.mean(dim=0).tolist(),
        "std": samples.std(dim=0).tolist(),
        "mean_distance_to_guidance": float((samples - guidance).norm(dim=1).mean()),
        "mean_distance_to_nearest_mode": float(min_dist.mean()),
        "mode_counts": counts.tolist(),
        "mode_fractions": (counts / counts.sum().clamp_min(1.0)).tolist(),
        "off_manifold_fraction_radius_0_5": float((min_dist > 0.5).float().mean()),
    }


def save_artifacts(
    output_dir: Path,
    config: ToyConfig,
    losses: Iterable[float],
    samples_by_mode: Mapping[str, Tensor],
    traces_by_mode: Mapping[str, Mapping[str, Tensor]],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    arrays: Dict[str, np.ndarray] = {
        "centers": five_gaussian_centers("cpu").numpy(),
        "guidance_point": np.array([config.guidance_x, config.guidance_y], dtype=np.float32),
        "train_losses": np.asarray(list(losses), dtype=np.float32),
    }
    for mode, samples in samples_by_mode.items():
        arrays[f"{mode}_samples"] = samples.numpy().astype(np.float32)
        for name, value in traces_by_mode[mode].items():
            arrays[f"{mode}_{name}"] = value.numpy()
    np.savez_compressed(output_dir / "samples.npz", **arrays)

    metadata = {
        "paper_setting": "Appendix B toy 2D five-Gaussian DDPM with objective and KL-constrained re-anchoring",
        "config": asdict(config),
        "summaries": {mode: summarize(samples, config) for mode, samples in samples_by_mode.items()},
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def load_model(path: Path, config: ToyConfig) -> tuple[EpsilonMLP, DDPMSchedule]:
    device = torch.device(config.device)
    model = EpsilonMLP(config.hidden_dim, config.time_dim).to(device)
    payload = torch.load(path, map_location=device)
    model.load_state_dict(payload["model"])
    schedule = DDPMSchedule(
        config.diffusion_steps, config.beta_start, config.beta_end, device
    )
    return model, schedule


def save_model(path: Optional[Path], model: EpsilonMLP, config: ToyConfig) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": asdict(config)}, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-in", type=Path)
    parser.add_argument("--checkpoint-out", type=Path)
    parser.add_argument("--modes", nargs="+", default=["ddpm", "objective", "omega"])
    for field_name, field_def in ToyConfig.__dataclass_fields__.items():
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
    config_kwargs = {
        name: getattr(args, name)
        for name in ToyConfig.__dataclass_fields__
        if hasattr(args, name)
    }
    config = ToyConfig(**config_kwargs)
    torch.manual_seed(config.seed)

    if args.checkpoint_in is not None:
        model, schedule = load_model(args.checkpoint_in, config)
        losses: list[float] = []
    else:
        model, schedule, losses = train_ddpm(config)
        save_model(args.checkpoint_out, model, config)

    samples_by_mode: Dict[str, Tensor] = {}
    traces_by_mode: Dict[str, Mapping[str, Tensor]] = {}
    for mode in args.modes:
        samples, traces = sample(model, schedule, config, mode)
        samples_by_mode[mode] = samples
        traces_by_mode[mode] = traces

    save_artifacts(args.output_dir, config, losses, samples_by_mode, traces_by_mode)


if __name__ == "__main__":
    main()
