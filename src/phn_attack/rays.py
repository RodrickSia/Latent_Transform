"""Preference rays on the 2-task simplex: ``(r_attack, r_penalty)``, summing to 1."""

import torch


def sample_ray(alpha: float, device, min_weight: float = 0.01) -> torch.Tensor:
    """Dirichlet(alpha, alpha) sample, kept away from the corners.

    EPO takes ``log(r * loss)``, so a weight that underflows to 0 breaks it.
    """
    ray = torch.distributions.Dirichlet(torch.full((2,), float(alpha))).sample()
    ray = ray.clamp_min(min_weight)
    return (ray / ray.sum()).to(device=device, dtype=torch.float32)


def ray_grid(n: int, min_weight: float = 0.05) -> list[tuple[float, float]]:
    """``n`` evenly spaced rays, ordered from attack-heavy to penalty-heavy."""
    if n < 1:
        raise ValueError("n must be at least 1.")
    if not 0 < min_weight < 0.5:
        raise ValueError("min_weight must be in (0, 0.5).")
    if n == 1:
        return [(0.5, 0.5)]
    step = (1 - 2 * min_weight) / (n - 1)
    return [(1 - (min_weight + i * step), min_weight + i * step) for i in range(n)]
