"""BPA backward pass for a torchvision ResNet surrogate.

Backward Propagation Attack, "Rethinking the Backward Propagation for Adversarial
Transferability" (Wang, Tong, He, NeurIPS 2023, arXiv 2306.12685). The forward pass is unchanged,
so predictions and loss values are identical; only the gradient that flows back through the
surrogate changes:

* ReLU: the derivative becomes the derivative of SiLU, sigmoid(x) * (1 + x * (1 - sigmoid(x))),
  instead of the hard 0/1 step. Applied in layer3[1:] and all of layer4 (the last eight
  bottleneck blocks), as in the TransferAttack reference implementation.
* Max-pooling (the 3x3 / stride 2 / padding 1 stem pool): the gradient of each window is spread
  over its inputs with softmax(temperature * x) instead of going only to the maximum
  (temperature 10 for ResNet-50).

Difference from the reference: the softmax subtracts the window maximum before exp, which is
mathematically identical but cannot overflow for large activations.
"""

import torch
from torch import nn
from torch.nn import functional as F


class _SiLUGradReLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x.clamp(min=0)

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        s = torch.sigmoid(x)
        return grad * (s * (1 + x * (1 - s)))


class BPAReLU(nn.Module):
    """ReLU forward, SiLU derivative backward."""

    def forward(self, x):
        return _SiLUGradReLU.apply(x)


class _SoftmaxGradMaxPool(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, temperature):
        out = F.max_pool2d(x, 3, 2, 1)
        ctx.save_for_backward(x)
        ctx.temperature = temperature
        ctx.out_hw = out.shape[2:]
        return out

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        b, c, h, w = x.shape
        oh, ow = ctx.out_hw
        windows = F.unfold(x, 3, padding=1, stride=2).reshape(b, c, 9, oh * ow)
        weights = torch.softmax(ctx.temperature * windows, dim=2)   # stable softmax per window
        spread = (weights * grad.reshape(b, c, 1, oh * ow)).reshape(b, c * 9, oh * ow)
        return F.fold(spread, (h, w), 3, padding=1, stride=2), None


class BPAMaxPool(nn.Module):
    """3x3 / stride 2 / padding 1 max-pool forward, temperature-softmax backward."""

    def __init__(self, temperature: float = 10.0):
        super().__init__()
        self.temperature = temperature

    def forward(self, x):
        return _SoftmaxGradMaxPool.apply(x, self.temperature)


def apply_bpa(model: nn.Module, temperature: float = 10.0) -> nn.Module:
    """Patch a torchvision ResNet in place with the BPA backward pass and return it."""
    for name in ("maxpool", "layer3", "layer4"):
        if not hasattr(model, name):
            raise ValueError("BPA is implemented for torchvision ResNets (needs maxpool, layer3, layer4).")
    pool = model.maxpool
    if (pool.kernel_size, pool.stride, pool.padding) not in ((3, 2, 1), ((3, 3), (2, 2), (1, 1))):
        raise ValueError("BPA expects the 3x3 / stride 2 / padding 1 ResNet stem max-pool.")
    model.maxpool = BPAMaxPool(temperature)
    for block in list(model.layer3)[1:] + list(model.layer4):
        block.relu = BPAReLU()
    return model
