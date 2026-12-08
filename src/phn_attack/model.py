"""Hypernetwork that maps a preference ray to a small latent-perturbation network.

    ray (2) --hypernet--> weights theta(ray)
    clean latent z0 --target net(theta)--> z_adv = z0 + delta

The target net is a 3-layer 3x3 conv net applied functionally, so one ray gives
one set of weights shared by the whole batch.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


def target_shapes(latent_channels: int, channels: int) -> dict[str, tuple[int, ...]]:
    return {
        "w0": (channels, latent_channels, 3, 3), "b0": (channels,),
        "w1": (channels, channels, 3, 3), "b1": (channels,),
        "w2": (latent_channels, channels, 3, 3), "b2": (latent_channels,),
    }


class RayHypernet(nn.Module):
    def __init__(
        self, latent_channels: int = 4, channels: int = 16, hidden: int = 64,
        max_delta: float | None = None,
    ):
        super().__init__()
        if max_delta is not None and max_delta <= 0:
            raise ValueError("max_delta must be positive (or None for unbounded).")
        self.max_delta = max_delta  # used by apply_target; saved with the checkpoint
        self.shapes = target_shapes(latent_channels, channels)
        self.ray_mlp = nn.Sequential(
            nn.Linear(2, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden),
        )
        self.heads = nn.ModuleDict({
            name: nn.Linear(hidden, math.prod(shape)) for name, shape in self.shapes.items()
        })
        # Start close to the identity (delta ~ 0), like the per-image attack that
        # starts at z0, but not exactly 0 so no gradient is exactly zero.
        for name in ("w2", "b2"):
            with torch.no_grad():
                self.heads[name].weight.mul_(1e-2)
                self.heads[name].bias.zero_()

    def forward(self, ray: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.ray_mlp(ray.reshape(1, 2))
        return {
            name: self.heads[name](features).reshape(shape)
            for name, shape in self.shapes.items()
        }


def apply_target(
    z_0: torch.Tensor, weights: dict[str, torch.Tensor], max_delta: float | None = None,
) -> torch.Tensor:
    """Residual latent perturbation: ``z_adv = z0 + conv(conv(conv(z0)))``.

    With ``max_delta`` the residual goes through ``max_delta * tanh(delta / max_delta)``.
    Unbounded residuals reached |z| of several thousand on attack-heavy rays, and
    the fp16 VAE decoder returns NaN from about |z| = 4000.
    """
    h = F.relu(F.conv2d(z_0, weights["w0"], weights["b0"], padding=1))
    h = F.relu(F.conv2d(h, weights["w1"], weights["b1"], padding=1))
    delta = F.conv2d(h, weights["w2"], weights["b2"], padding=1)
    if max_delta is not None:
        delta = max_delta * torch.tanh(delta / max_delta)
    return z_0 + delta


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
