"""OPS-style gradient: average the attack gradient over random operator chains applied to
randomly noised neighbours of the current adversarial image.

Follows the reference implementation of OPS ("Boosting Adversarial Transferability through
Augmentation in Hypothesis Space", Guo et al., CVPR 2025) in the TransferAttack repository
(transferattack/input_transformation/ops.py):

* 31 basic operators: identity, vertical/horizontal flip, vertical/horizontal cyclic shift,
  rotations of +-5, +-15, +-45, +-90 and 180 degrees, intensity scaling x/s for s = 2..8,
  and DIM-style resize-and-pad with rate 1.1, 1.3, ..., 2.9;
* every operator applied to the image is a chain of ``level`` basic operators, drawn
  uniformly with replacement, with ``level`` drawn from ``levels`` (default 2, 3, 4);
* a fixed pool of uniform noise tensors with radius ``beta * eps * ratio`` for
  ratio in 0.25, 0.5, ..., 1.5 is drawn once per image; each step samples ``n_neighbors``
  of them, and each noised neighbour is seen through ``n_operators`` operator chains;
* the gradient is the plain average over the current image itself plus all
  ``n_neighbors * n_operators`` samples.

Only the gradient computation changes. The noise and the operators are never written into
the adversarial image: the caller injects the returned gradient into the latent optimization
(the generative part of the attack is unchanged).

Difference from the reference: images are resized to the surrogate's crop size before the
classifier (our images are 256x256 and the surrogate takes 224x224), and the sampling uses the
torch RNG so runs are reproducible with ``torch.manual_seed``.
"""

from collections.abc import Callable, Sequence

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.transforms.functional import rotate

from vae.loss import margin_loss

Op = Callable[[torch.Tensor], torch.Tensor]
NOISE_RATIOS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5)


def _randint(low: int, high: int) -> int:
    """Uniform integer in [low, high) from the torch RNG."""
    return int(torch.randint(low, high, ()).item())


def _shift(dim: int) -> Op:
    def op(x: torch.Tensor) -> torch.Tensor:
        return x.roll(_randint(0, x.shape[dim]), dims=dim)
    return op


def _rotate(angle: float) -> Op:
    return lambda x: rotate(x, angle)


def _scale(factor: float) -> Op:
    return lambda x: x / factor


def _resize_pad(rate: float) -> Op:
    """DIM-style: random resize up to ``rate``, random zero padding, resize back."""
    def op(x: torch.Tensor) -> torch.Tensor:
        size = x.shape[-1]
        target = int(size * rate)
        rnd = _randint(min(size, target), max(size, target) + (1 if size == target else 0))
        rescaled = F.interpolate(x, size=(rnd, rnd), mode="bilinear", align_corners=False)
        rem = max(target - rnd, 0)
        top, left = _randint(0, rem + 1), _randint(0, rem + 1)
        padded = F.pad(rescaled, (left, rem - left, top, rem - top), value=0.0)
        return F.interpolate(padded, size=(size, size), mode="bilinear", align_corners=False)
    return op


def basic_operators() -> list[Op]:
    ops: list[Op] = [lambda x: x, lambda x: x.flip(dims=(2,)), lambda x: x.flip(dims=(3,)), _shift(2), _shift(3)]
    ops += [_rotate(a) for a in (5, -5, 15, -15, 45, -45, 90, -90, 180)]
    ops += [_scale(s) for s in range(2, 9)]
    ops += [_resize_pad(1.1 + 0.2 * i) for i in range(10)]
    return ops


BASIC_OPERATORS = basic_operators()


def sample_chain(levels: Sequence[int] = (2, 3, 4)) -> Callable[[torch.Tensor], torch.Tensor]:
    """A random composition of ``level`` basic operators (drawn with replacement)."""
    level = levels[_randint(0, len(levels))]
    chain = [BASIC_OPERATORS[_randint(0, len(BASIC_OPERATORS))] for _ in range(level)]

    def apply(x: torch.Tensor) -> torch.Tensor:
        for op in chain:
            x = op(x)
        return x
    return apply


def noise_pool(shape: Sequence[int], eps: float, n_neighbors: int, beta: float, device) -> torch.Tensor:
    """Fixed per-image pool of uniform noise: n_neighbors tensors for each radius beta*eps*ratio."""
    noises = []
    for ratio in NOISE_RATIOS:
        radius = beta * eps * ratio
        noises.append((torch.rand((n_neighbors, *shape), device=device) * 2 - 1) * radius)
    return torch.cat(noises)


def ops_gradient(
    adversarial: torch.Tensor,
    label: torch.Tensor,
    surrogate: nn.Module,
    pool: torch.Tensor,
    *,
    n_neighbors: int,
    n_operators: int,
    crop_size: int,
    mean: Sequence[float],
    std: Sequence[float],
    objective: str = "margin",
    kappa: float = 0.0,
    levels: Sequence[int] = (2, 3, 4),
    batch_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean attack objective (maximize-form, like ``eot_loss``) and its OPS-averaged gradient
    with respect to ``adversarial`` (shape (1, 3, H, W), values in [0, 1])."""
    if objective not in ("margin", "ce"):
        raise ValueError(f"Unsupported objective: {objective!r}")
    if n_neighbors <= 0 or n_operators <= 0:
        raise ValueError("n_neighbors and n_operators must be positive.")
    x = adversarial.detach().requires_grad_(True)
    mean_t = torch.tensor(mean, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)

    def total(images: torch.Tensor) -> torch.Tensor:
        images = F.interpolate(images, size=(crop_size, crop_size), mode="bilinear", align_corners=False)
        logits = surrogate((images - mean_t) / std_t)
        labels = label.expand(images.shape[0])
        if objective == "ce":
            return nn.functional.cross_entropy(logits, labels, reduction="sum")
        return margin_loss(logits, labels, kappa) * images.shape[0]

    picks = torch.randperm(pool.shape[0], device=pool.device)[:n_neighbors]
    grad = torch.zeros_like(x)
    value = torch.zeros((), device=x.device)
    pending: list[torch.Tensor] = [x]          # the current image itself (the "+1" term)
    count = 0

    def flush() -> None:
        nonlocal grad, value, count, pending
        if not pending:
            return
        batch = torch.cat(pending)
        loss = total(batch)
        grad = grad + torch.autograd.grad(loss, x)[0]
        value = value + loss.detach()
        count += batch.shape[0]
        pending = []

    for idx in picks.tolist():
        near = x + pool[idx:idx + 1]
        for _ in range(n_operators):
            pending.append(sample_chain(levels)(near))
            if len(pending) >= batch_size:
                flush()
    flush()
    return value / count, grad / count
