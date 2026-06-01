"""Procedural multi-agent driving scenes for compact OMEGA experiments.

The real paper trains Nexus on nuPlan and evaluates on nuPlan/Waymo. Those
assets are not available in this workspace, so this module provides a small
straight-road substitute with the same state semantics: agent, time, and
state dimensions for position, speed, and heading.
"""

from __future__ import annotations

import torch
from torch import Tensor


LANE_CENTERS = torch.tensor([-1.8, 1.8], dtype=torch.float32)
ROAD_HALF_WIDTH = 4.2
DT = 0.5
STATE_DIM = 4


def state_scale(device: torch.device | str = "cpu") -> Tensor:
    return torch.tensor([25.0, 4.5, 12.0, 0.7], dtype=torch.float32, device=device)


def normalize_scene(scene: Tensor) -> Tensor:
    return scene / state_scale(scene.device)


def denormalize_scene(scene: Tensor) -> Tensor:
    return scene * state_scale(scene.device)


def sample_batch(
    batch_size: int,
    agents: int,
    horizon: int,
    device: torch.device,
) -> Tensor:
    """Sample non-colliding straight-road trajectories.

    Returns physical states shaped ``[batch, agents, horizon, 4]`` with
    ``[x, y, speed, heading]``. Agents are separated longitudinally at the
    initial frame and then move with smooth, lane-following dynamics.
    """

    lane_ids = torch.randint(0, 2, (batch_size, agents), device=device)
    lanes = LANE_CENTERS.to(device)[lane_ids]
    order = torch.arange(agents, dtype=torch.float32, device=device)[None, :]
    base_x = -18.0 + 11.0 * order + 2.0 * torch.randn(batch_size, agents, device=device)
    speed0 = 5.5 + 2.5 * torch.rand(batch_size, agents, device=device)
    accel = 0.25 * torch.randn(batch_size, agents, device=device)
    phase = 6.28318530718 * torch.rand(batch_size, agents, device=device)

    times = torch.arange(horizon, dtype=torch.float32, device=device) * DT
    t = times[None, None, :]
    speed = (speed0[:, :, None] + accel[:, :, None] * t).clamp(2.0, 11.5)
    x = base_x[:, :, None] + speed0[:, :, None] * t + 0.5 * accel[:, :, None] * t.square()
    y = lanes[:, :, None] + 0.12 * torch.sin(0.8 * t + phase[:, :, None])
    dy = 0.12 * 0.8 * torch.cos(0.8 * t + phase[:, :, None])
    heading = torch.atan2(dy, speed.clamp_min(1e-4)).clamp(-0.35, 0.35)
    return torch.stack([x, y, speed, heading], dim=-1)


def goal_from_scene(scene: Tensor, agent_index: int = 0) -> Tensor:
    """Create a feasible terminal goal for one target agent.

    The goal asks the agent to make realistic longitudinal progress while
    staying near its current lane center. This keeps the controllability target
    inside the training distribution; the challenge is satisfying the requested
    endpoint while preserving multi-agent scene validity.
    """

    start = scene[:, agent_index, 0, :2]
    current_lane = scene[:, agent_index, 0, 1]
    lane_center = torch.where(
        current_lane > 0,
        torch.full_like(current_lane, 1.8),
        torch.full_like(current_lane, -1.8),
    )
    return torch.stack([start[:, 0] + 36.0, lane_center], dim=-1)
