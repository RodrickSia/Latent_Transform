"""The Stable Diffusion 1.5 VAE: one place to load it, encode images and decode latents."""

import torch
from diffusers import AutoencoderKL
from torch import Tensor

import config as cfg


def load_vae(device: str | torch.device) -> AutoencoderKL:
    """Frozen fp16 SD-1.5 VAE on ``device``."""
    vae = AutoencoderKL.from_pretrained(cfg.VAE_MODEL, subfolder="vae", torch_dtype=torch.float16)
    vae.to(device).eval().requires_grad_(False)
    return vae


def encode(vae: AutoencoderKL, x: Tensor) -> Tensor:
    """Images in [-1, 1], (B, 3, H, W) -> latent mode z0 in float32, (B, 4, H/8, W/8)."""
    return vae.encode(x.to(vae.dtype), return_dict=False)[0].mode().float()


def decode(vae: AutoencoderKL, z: Tensor) -> Tensor:
    """Latent -> raw decoder output (roughly [-1, 1], VAE dtype). Differentiable w.r.t. ``z``."""
    return vae.decode(z.to(vae.dtype), return_dict=False)[0]  # pyright: ignore[reportArgumentType]
