import copy
import unittest

import torch
from torch.nn import functional as F
from torchvision.models import resnet50

from vae.bpa import BPAMaxPool, BPAReLU, apply_bpa


class BPATest(unittest.TestCase):
    def test_relu_forward_exact_backward_is_silu_derivative(self):
        x = torch.tensor([-3.0, -0.5, 0.0, 0.5, 3.0], requires_grad=True)
        y = BPAReLU()(x)
        self.assertTrue(torch.equal(y, torch.relu(x)))
        y.sum().backward()
        ref = torch.tensor([-3.0, -0.5, 0.0, 0.5, 3.0], requires_grad=True)
        F.silu(ref).sum().backward()
        torch.testing.assert_close(x.grad, ref.grad)

    def test_maxpool_forward_exact_backward_matches_reference_softmax(self):
        torch.manual_seed(0)
        x = torch.rand(2, 3, 9, 9, requires_grad=True)
        y = BPAMaxPool(10.0)(x)
        torch.testing.assert_close(y, F.max_pool2d(x, 3, 2, 1))
        g = torch.randn_like(y)
        y.backward(g)
        # TransferAttack reference formula (zero-padded unfold, exp without max shift).
        b, c, h, w = x.shape
        win = F.unfold(x.detach(), 3, padding=1, stride=2).reshape(b, c, 9, -1)
        e = torch.exp(10 * win)
        ref = (g.reshape(b, c, 1, -1) * e / e.sum(2, keepdim=True)).reshape(b, c * 9, -1)
        torch.testing.assert_close(x.grad, F.fold(ref, (h, w), 3, padding=1, stride=2))

    def test_maxpool_backward_does_not_overflow(self):
        x = torch.full((1, 1, 4, 4), 50.0, requires_grad=True)
        BPAMaxPool(10.0)(x).sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_resnet_forward_unchanged_gradient_changed(self):
        torch.manual_seed(0)
        plain = resnet50().eval()
        patched = apply_bpa(copy.deepcopy(plain))
        self.assertEqual(sum(isinstance(m, BPAReLU) for m in patched.modules()), 8)
        x = torch.rand(1, 3, 64, 64)
        grads = []
        for model in (plain, patched):
            xi = x.clone().requires_grad_(True)
            out = model(xi)
            out[0, 1].backward()
            grads.append((out.detach(), xi.grad))
        torch.testing.assert_close(grads[0][0], grads[1][0])
        self.assertFalse(torch.allclose(grads[0][1], grads[1][1]))

    def test_rejects_non_resnet(self):
        with self.assertRaises(ValueError):
            apply_bpa(torch.nn.Sequential(torch.nn.Linear(2, 2)))


if __name__ == "__main__":
    unittest.main()
