"""Frozen diffusion backbone for the trajectory benchmark (hidden test-split copy).

A small residual-MLP DDPM that predicts the noise of the normalised future
trajectory given the observed history.  It plays the role of the paper's
pretrained scene generator: methods may only *query* it, never retrain it.

Self-contained copy for the hidden test: the test evaluator must not import
anything outside eval/test/.  The weights trained on the hidden world live in
eval/test/assets/ and are exposed to methods only through a counted remote
``denoiser(x_t, t)`` callable.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

NUM_STEPS = 100
X_SHAPE = (16, 2)
COND_DIM = 11


def cosine_alphas_cumprod(num_steps: int = NUM_STEPS, s: float = 0.008) -> Tensor:
    steps = torch.arange(num_steps + 1, dtype=torch.float64)
    f = torch.cos(((steps / num_steps) + s) / (1 + s) * math.pi / 2) ** 2
    abar = f / f[0]
    betas = (1 - abar[1:] / abar[:-1]).clamp(1e-5, 0.999)
    return torch.cumprod(1 - betas, 0).float()


def schedule_dict(num_steps: int = NUM_STEPS) -> dict:
    abar = cosine_alphas_cumprod(num_steps)
    abar_prev = torch.cat([torch.ones(1), abar[:-1]])
    betas = 1 - abar / abar_prev
    return {
        "num_steps": num_steps,
        "alphas_cumprod": abar.tolist(),
        "betas": betas.tolist(),
    }


def history_features(history: Tensor, dt: float = 0.5) -> Tensor:
    """Conditioning features from ``[n, H+1, 2]`` history (origin last)."""
    h = history
    d1 = h[:, -1] - h[:, -2]
    d2 = h[:, -2] - h[:, -3]
    s1 = d1.norm(dim=-1)
    s2 = d2.norm(dim=-1)
    a_est = (s1 - s2) / (dt * dt)
    ang = torch.atan2(d1[:, 1], d1[:, 0]) - torch.atan2(d2[:, 1], d2[:, 0])
    ang = torch.atan2(torch.sin(ang), torch.cos(ang))
    w_est = ang / dt
    past = (h[:, :-1] / 10.0).flatten(1)
    return torch.cat([past, (s1 / dt / 10.0)[:, None], (a_est / 2.0)[:, None], (w_est * 5.0)[:, None]], dim=-1)


class SinusoidalEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        half = dim // 2
        freqs = torch.exp(-math.log(10_000.0) * torch.arange(half, dtype=torch.float32) / max(half - 1, 1))
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, t: Tensor) -> Tensor:
        args = t.float()[:, None] * self.freqs[None, :]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, 2 * width)
        self.fc2 = nn.Linear(2 * width, width)

    def forward(self, h: Tensor, emb: Tensor) -> Tensor:
        z = self.norm(h) + emb
        return h + self.fc2(F.silu(self.fc1(z)))


class ResMLPDenoiser(nn.Module):
    def __init__(self, width: int = 320, depth: int = 4, temb: int = 128) -> None:
        super().__init__()
        x_dim = X_SHAPE[0] * X_SHAPE[1]
        self.time = nn.Sequential(SinusoidalEmbedding(temb), nn.Linear(temb, width), nn.SiLU(), nn.Linear(width, width))
        self.cond = nn.Sequential(nn.Linear(COND_DIM, width), nn.SiLU(), nn.Linear(width, width))
        self.inp = nn.Linear(x_dim, width)
        self.blocks = nn.ModuleList([ResBlock(width) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, x_dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x_t: Tensor, t: Tensor, cond: Tensor) -> Tensor:
        emb = self.time(t) + self.cond(cond)
        h = self.inp(x_t.flatten(1))
        for block in self.blocks:
            h = block(h, emb)
        return self.out(F.silu(self.out_norm(h))).view(-1, *X_SHAPE)


def compute_normalization(world, device: torch.device, n: int = 200_000, seed: int = 11) -> tuple[Tensor, Tensor]:
    g = torch.Generator(device=device).manual_seed(seed)
    states = world.sample_states(n, g)
    fut, _ = world.sample_futures(states, g)
    mean = fut.mean(0)
    std = fut.std(0).clamp_min(0.1)
    return mean.cpu(), std.cpu()


def train_backbone(
    world,
    device: torch.device,
    steps: int = 60_000,
    batch: int = 4096,
    lr: float = 2e-3,
    seed: int = 0,
    log_every: int = 2000,
) -> tuple[ResMLPDenoiser, dict]:
    mean, std = compute_normalization(world, device)
    mean_d, std_d = mean.to(device), std.to(device)
    abar = cosine_alphas_cumprod().to(device)
    torch.manual_seed(seed)
    g = torch.Generator(device=device).manual_seed(seed + 1)
    model = ResMLPDenoiser().to(device)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    log: list[dict] = []
    running = 0.0
    for step in range(1, steps + 1):
        states = world.sample_states(batch, g)
        hist = world.history(states)
        fut, _ = world.sample_futures(states, g)
        x0 = (fut - mean_d) / std_d
        cond = history_features(hist)
        t = torch.randint(0, NUM_STEPS, (batch,), generator=g, device=device)
        noise = torch.randn(x0.shape, generator=g, device=device)
        ab = abar[t].view(-1, 1, 1)
        x_t = ab.sqrt() * x0 + (1 - ab).sqrt() * noise
        loss = F.mse_loss(model(x_t, t, cond), noise)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        decay = min(0.9995, (1 + step) / (10 + step))
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(decay).add_(pm.detach(), alpha=1 - decay)
        running += float(loss.detach())
        if step % log_every == 0:
            log.append({"step": step, "loss": running / log_every})
            print(f"[backbone:{world.name}] step {step} loss {running / log_every:.4f}", flush=True)
            running = 0.0
    meta = {
        "world": world.name,
        "arch": {"width": 320, "depth": 4, "temb": 128},
        "normalization": {"mean": mean.tolist(), "std": std.tolist()},
        "diffusion": schedule_dict(),
        "train_steps": steps,
        "batch": batch,
        "loss_log": log,
    }
    return ema.cpu(), meta


def save_backbone(model: ResMLPDenoiser, meta: dict, weights_path: Path, meta_path: Path) -> None:
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().to(torch.float16) for k, v in model.state_dict().items()}
    torch.save(state, weights_path)
    meta_path.write_text(json.dumps(meta, indent=1) + "\n")


def load_backbone(weights_path: Path, meta_path: Path) -> tuple[ResMLPDenoiser, dict]:
    meta = json.loads(Path(meta_path).read_text())
    model = ResMLPDenoiser(**meta["arch"])
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict({k: v.float() for k, v in state.items()})
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, meta
