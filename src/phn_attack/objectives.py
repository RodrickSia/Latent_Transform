"""Two-task objective vector for Pareto methods (LS / EPO sweeps and PHN).

Both entries are *minimized* and non-negative, which EPO requires (its
``mu()`` raises on negative losses):

    losses[0]  attack loss      -> small when the surrogate is fooled
    losses[1]  penalty loss     -> small when the image/latent barely changed

A preference ray is ordered the same way: ``ray = (r_attack, r_penalty)``.
"""

from dataclasses import dataclass
from collections.abc import Sequence

import torch
from torch import nn

import config as cfg
from vae.loss import eot_loss, soft_penalty


@dataclass(frozen=True)
class ObjectiveSettings:
    k: int = cfg.K
    crop_size: int = cfg.CROP_SIZE
    mean: Sequence[float] = cfg.IMAGENET_MEAN
    std: Sequence[float] = cfg.IMAGENET_STD
    objective: str = cfg.OBJECTIVE
    kappa: float = cfg.KAPPA
    epsilon: float = cfg.EPSILON
    penalty_norm: str = "l2"
    latent_mode: bool = False
    penalty_scale: float = 1.0  # unit-matching knob between the two tasks


def attack_loss(
    adversarial: torch.Tensor, labels: torch.Tensor, surrogate: nn.Module,
    settings: ObjectiveSettings,
) -> torch.Tensor:
    """Non-negative loss to minimize, built from the maximize-form ``eot_loss``.

    margin: ``kappa - mean(min(best_other - true, kappa))``, a hinge that is
            0 once every sample leads by ``kappa`` logits.
    ce:     ``exp(-CE)``, the (geometric-mean) probability of the true class.
    """
    eot = eot_loss(
        adversarial, labels, surrogate, settings.k, settings.crop_size,
        settings.mean, settings.std, settings.objective, settings.kappa,
    )
    if settings.objective == "margin":
        return settings.kappa - eot
    return torch.exp(-eot)


def penalty_loss(
    adversarial: torch.Tensor, original: torch.Tensor,
    z_adv: torch.Tensor, z_0: torch.Tensor, settings: ObjectiveSettings,
) -> torch.Tensor:
    """Per-image penalty, averaged over the batch.

    ``soft_penalty``'s L2 is a norm over everything it is given, so a batch
    would scale it by sqrt(B). Evaluating image by image keeps it comparable
    with the single-image attack.
    """
    if settings.penalty_norm == "none":
        raise ValueError("A Pareto front needs a penalty; 'none' gives a single point.")
    values = []
    for i in range(adversarial.shape[0]):
        if settings.latent_mode:
            value = soft_penalty(
                epsilon=settings.epsilon, latent_mode=True, norm=settings.penalty_norm,
                adversarial_latent_vector=z_adv[i:i + 1], original_latent_vector=z_0[i:i + 1],
            )
        else:
            value = soft_penalty(
                adversarial[i:i + 1], original[i:i + 1], settings.epsilon,
                norm=settings.penalty_norm,
            )
        values.append(value)
    return settings.penalty_scale * torch.stack(values).mean()


def objective_vector(
    adversarial: torch.Tensor, original: torch.Tensor,
    z_adv: torch.Tensor, z_0: torch.Tensor,
    labels: torch.Tensor, surrogate: nn.Module, settings: ObjectiveSettings,
) -> torch.Tensor:
    return torch.stack((
        attack_loss(adversarial, labels, surrogate, settings),
        penalty_loss(adversarial, original, z_adv, z_0, settings),
    ))
