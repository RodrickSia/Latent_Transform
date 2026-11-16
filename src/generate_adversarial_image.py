import logging
import time
from collections.abc import Sequence
from typing import TypedDict, cast

import numpy as np
import torch
from diffusers import AutoencoderKL
from diffusers.image_processor import VaeImageProcessor
from PIL import Image
from torch import nn
from tqdm.auto import tqdm

from loss import eot_loss, soft_penalty
from utils import depthwise_smoothing


logger = logging.getLogger("vae_experiment.attack")


class AttackSettings(TypedDict):
    steps: int
    k: int
    epsilon: float
    penalty_weight: float
    learning_rate: float
    smoothing_interval: int
    kernel_size: int
    sigma: float
    width: int
    height: int
    crop_size: int
    mean: Sequence[float]
    std: Sequence[float]
    objective: str
    kappa: float
    penalty_norm: str
    latent_mode: bool
    lr_schedule: bool
    log_interval: int
    linf_eps: float | None


def generate_adversarial_image(
    vae: AutoencoderKL,
    surrogate_model: nn.Module,
    image: Image.Image,
    label: int,
    *,
    steps: int,
    k: int,
    epsilon: float,
    penalty_weight: float,
    learning_rate: float,
    smoothing_interval: int,
    kernel_size: int,
    sigma: float,
    width: int,
    height: int,
    crop_size: int,
    mean: Sequence[float],
    std: Sequence[float],
    objective: str = "margin",
    kappa: float = 0.0,
    penalty_norm: str = "l2",
    latent_mode: bool = False,
    lr_schedule: bool = False,
    log_interval: int,
    linf_eps: float | None = None,
) -> Image.Image:
    """Attack one PIL image and return its final RGB image.

    Both models must already be on the same device. They are frozen and placed
    in evaluation mode. The caller controls seeding, logging, and saving.

    With ``lr_schedule`` the Adam step size is ``learning_rate * gamma``, where
    gamma (clamped to [0.1, 10]) shrinks by 0.9 when the mean pixel distance
    grows and grows by 1.1 when it shrinks. Without it the rate is constant.

    With ``linf_eps`` (0-1 scale) the L-inf budget is enforced inside the loop:
    every step the loss is computed on
    ``x_adv = clamp(x0 + eps * tanh((D(z) - D(z0)) / eps), 0, 1)``, so the
    optimizer only sees images within ``eps`` of the clean image. The change is
    measured against the VAE reconstruction D(z0), so reconstruction error does
    not use up the budget, and tanh keeps a gradient at the bound (a clamp
    would zero it). The returned PNG is clipped again in uint8 space, so
    ``max|x_adv - x0| <= eps`` holds exactly. ``None`` (default) keeps the
    original unconstrained attack, unchanged.
    """
    if min(steps, k, smoothing_interval, log_interval) <= 0:
        raise ValueError("Steps, EOT samples, smoothing interval, and log interval must be positive.")
    if not 0 <= label < 1000:
        raise ValueError("Label must be an ImageNet class index in [0, 999].")
    if linf_eps is not None and not 0 < linf_eps <= 1:
        raise ValueError("linf_eps must be in (0, 1] (0-1 pixel scale) or None.")
    vae.eval().requires_grad_(False)
    surrogate_model.eval().requires_grad_(False)
    device = next(vae.parameters()).device
    processor = VaeImageProcessor(vae_scale_factor=8)
    resized = image.convert("RGB").resize((width, height))
    x = processor.preprocess(resized).to(device=device, dtype=vae.dtype)
    target = torch.tensor([label], device=device, dtype=torch.long)
    started = time.perf_counter()
    logger.info("Encoding input | class_id=%d", label)
    with torch.no_grad():
        z_0 = vae.encode(x, return_dict=False)[0].mode().float()
    z = z_0.clone().requires_grad_(True)
    logger.info("Latent ready | shape=%s | dtype=%s", tuple(z.shape), z.dtype)
    optimizer = torch.optim.Adam([z], lr=learning_rate)
    original = (x.float() / 2 + 0.5).clamp(0, 1)
    reference = None
    if linf_eps is not None:
        # Exact clean pixels (x is float16) and the VAE reconstruction to anchor the change.
        original = torch.from_numpy(np.asarray(resized, dtype=np.float32) / 255).permute(2, 0, 1)
        original = original.unsqueeze(0).to(device)
        with torch.no_grad():
            reconstruction = vae.decode(z_0.to(dtype=vae.dtype), return_dict=False)[0]  # pyright: ignore[reportArgumentType]
            reference = reconstruction.float() / 2 + 0.5
        logger.info("In-loop L-inf budget | eps=%.6f (%.2f/255)", linf_eps, linf_eps * 255)

    def bounded(decoded: torch.Tensor) -> torch.Tensor:
        """Decoder output -> image in [0, 1] (bounded to the eps-ball when enabled)."""
        image = decoded.float() / 2 + 0.5
        if linf_eps is None or reference is None:
            return image
        return (original + linf_eps * torch.tanh((image - reference) / linf_eps)).clamp(0, 1)
    previous_distance = None
    gamma = 1.0

    progress = tqdm(
        range(1, steps + 1), desc="Optimizing latent", unit="step",
        leave=False, dynamic_ncols=True, disable=None,
    )

    for step in progress:
        decoded = vae.decode(z.to(dtype=vae.dtype), return_dict=False)[0]  # pyright: ignore[reportArgumentType]
        # Algorithm 1 evaluates both loss terms on the raw decoder output; the
        # soft penalty, not a clamp, is what keeps pixels inside [0, 1].
        # With linf_eps both terms use the budget-bounded image instead.
        adversarial = bounded(decoded)
        classification_loss = eot_loss(
            adversarial, target, surrogate_model, k, crop_size, mean, std,
            objective, kappa,
        )
        if latent_mode:
            penalty = soft_penalty(
                epsilon=epsilon, latent_mode=True, norm=penalty_norm,
                adversarial_latent_vector=z, original_latent_vector=z_0,
            )
        else:
            penalty = soft_penalty(adversarial, original, epsilon, norm=penalty_norm)

        loss = -classification_loss + penalty_weight * penalty

        if not torch.isfinite(loss).item():
            logger.error("Non-finite loss at step %d/%d", step, steps)
            raise FloatingPointError(f"Non-finite loss at step {step}/{steps}.")

        if lr_schedule:
            cur_distance = (adversarial.detach() - original).abs().mean().item()
            if previous_distance is not None:
                if cur_distance > previous_distance:
                    gamma *= 0.9
                elif cur_distance < previous_distance:
                    gamma *= 1.1
            gamma = max(0.1, min(10.0, gamma))
            previous_distance = cur_distance
            for group in optimizer.param_groups:
                group["lr"] = learning_rate * gamma

        if step == 1 or step % log_interval == 0 or step == steps:
            progress.set_postfix(
                loss=f"{loss.item():.4f}", penalty=f"{penalty.item():.4f}",
                lr=f"{learning_rate * gamma:.6g}",
            )
            logger.info(
                "Step %d/%d (pre-update) | loss=%.6f | eot_%s=%.6f | "
                "penalty=%.6f | pixel_linf=%.6f | gamma=%.6f | lr=%.6g | elapsed=%.1fs",
                step, steps, loss.item(), objective, classification_loss.item(),
                penalty.item(),
                (adversarial.detach() - original).abs().max().item(),
                gamma, learning_rate * gamma,
                time.perf_counter() - started,
            )

        optimizer.zero_grad()
        loss.backward()

        if z.grad is None or not torch.isfinite(z.grad).all().item():
            raise FloatingPointError(f"Missing or non-finite latent gradient at step {step}.")
        optimizer.step()

        if not torch.isfinite(z).all().item():
            raise FloatingPointError(f"Non-finite latent after step {step}.")

        if step % smoothing_interval == 0:
            with torch.no_grad():
                delta = depthwise_smoothing(z - z_0, kernel_size, sigma)
                z.copy_(z_0 + delta)
            logger.info("Applied latent smoothing after step %d", step)

    logger.info("Decoding final latent")
    with torch.no_grad():
        decoded = vae.decode(z.to(dtype=vae.dtype), return_dict=False)[0]  # pyright: ignore[reportArgumentType]
        if not torch.isfinite(decoded).all().item():
            raise FloatingPointError("Non-finite final decoded image.")
        if linf_eps is not None:
            clean = np.asarray(resized, dtype=np.int16)
            adversarial = bounded(decoded)[0].permute(1, 2, 0).cpu().numpy()
            pixels = np.rint(adversarial * 255).astype(np.int16)
            budget = int(np.floor(linf_eps * 255 + 1e-6))
            pixels = np.clip(pixels, clean - budget, clean + budget).clip(0, 255).astype(np.uint8)
            return Image.fromarray(pixels)
        return cast(
            list[Image.Image], processor.postprocess(decoded.float(), output_type="pil")
        )[0]
