import io
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torch import nn

import config as cfg
from vae import main, ops
from vae.generate_adversarial_image import generate_adversarial_image
from vae.loss import margin_loss


class TinyVAE(nn.Module):
    dtype = torch.float32

    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))

    def encode(self, image, return_dict=False):
        latent = nn.functional.avg_pool2d(image.float(), 8)
        return (SimpleNamespace(sample=lambda: latent, mode=lambda: latent),)

    def decode(self, latent, return_dict=False):
        return (nn.functional.interpolate(latent, size=(32, 32)).tanh(),)


def classifier():
    torch.manual_seed(0)
    return nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 1000)).eval()


def attack(**kwargs):
    image = Image.fromarray((np.random.default_rng(0).random((32, 32, 3)) * 255).astype(np.uint8))
    settings = dict(steps=3, k=1, epsilon=16 / 255, penalty_weight=0.0, learning_rate=0.5,
                    smoothing_interval=10, kernel_size=3, sigma=0.5, width=32, height=32,
                    crop_size=16, mean=cfg.IMAGENET_MEAN, std=cfg.IMAGENET_STD, log_interval=3)
    settings.update(kwargs)
    torch.manual_seed(0)
    return image, generate_adversarial_image(TinyVAE(), classifier(), image, 2, **settings)


class OperatorTests(unittest.TestCase):
    def test_pool_has_the_31_reference_operators(self):
        self.assertEqual(len(ops.BASIC_OPERATORS), 31)

    def test_every_operator_keeps_shape_and_passes_gradients(self):
        for i, op in enumerate(ops.BASIC_OPERATORS):
            with self.subTest(op=i):
                x = torch.rand(1, 3, 32, 32, requires_grad=True)
                y = op(x)
                self.assertEqual(y.shape, x.shape)
                y.sum().backward()
                self.assertTrue(torch.isfinite(x.grad).all())

    def test_chains_have_the_requested_length_range(self):
        torch.manual_seed(0)
        for _ in range(20):
            self.assertEqual(ops.sample_chain((2, 3, 4))(torch.rand(1, 3, 32, 32)).shape, (1, 3, 32, 32))

    def test_noise_pool_radii(self):
        pool = ops.noise_pool((3, 8, 8), eps=0.1, n_neighbors=5, beta=2.0, device="cpu")
        self.assertEqual(pool.shape, (30, 3, 8, 8))
        self.assertLessEqual(pool.abs().max().item(), 2.0 * 0.1 * 1.5 + 1e-6)


class GradientTests(unittest.TestCase):
    def test_identity_operators_and_zero_noise_reduce_to_the_plain_gradient(self):
        model = classifier()
        x = torch.rand(1, 3, 32, 32)
        label = torch.tensor([2])
        mean, std = cfg.IMAGENET_MEAN, cfg.IMAGENET_STD
        with patch.object(ops, "BASIC_OPERATORS", [lambda t: t]):
            value, grad = ops.ops_gradient(x, label, model, torch.zeros(6, 3, 32, 32), n_neighbors=3, n_operators=4,
                                           crop_size=16, mean=mean, std=std, batch_size=5)
        leaf = x.clone().requires_grad_(True)
        img = nn.functional.interpolate(leaf, size=(16, 16), mode="bilinear", align_corners=False)
        ref = margin_loss(model((img - torch.tensor(mean).view(1, 3, 1, 1)) / torch.tensor(std).view(1, 3, 1, 1)), label)
        ref.backward()
        torch.testing.assert_close(value, ref.detach())
        torch.testing.assert_close(grad, leaf.grad)

    def test_rejects_non_positive_counts(self):
        with self.assertRaises(ValueError):
            ops.ops_gradient(torch.rand(1, 3, 32, 32), torch.tensor([2]), classifier(), torch.zeros(6, 3, 32, 32),
                             n_neighbors=0, n_operators=4, crop_size=16, mean=cfg.IMAGENET_MEAN, std=cfg.IMAGENET_STD)


class AttackTests(unittest.TestCase):
    def test_ops_replaces_eot(self):
        with patch("vae.generate_adversarial_image.eot_loss", side_effect=AssertionError("EOT must not run")):
            _, out = attack(ops_neighbors=2, ops_operators=3)
        self.assertEqual(out.size, (32, 32))

    def test_default_still_uses_eot(self):
        with patch("vae.generate_adversarial_image.ops_gradient", side_effect=AssertionError("OPS must not run")):
            _, out = attack()
        self.assertEqual(out.size, (32, 32))

    def test_budget_still_holds_with_ops(self):
        image, out = attack(ops_neighbors=2, ops_operators=3, linf_eps=8 / 255, learning_rate=2.0)
        delta = np.asarray(out, dtype=np.int16) - np.asarray(image.resize((32, 32)), dtype=np.int16)
        self.assertLessEqual(np.abs(delta).max(), 8)

    def test_rejects_half_enabled_ops(self):
        with self.assertRaises(ValueError):
            attack(ops_neighbors=2, ops_operators=0)


class CliTests(unittest.TestCase):
    def test_flags(self):
        args = main.parse_args(["--transfer-model", "all", "--run-name", "x", "--ops-neighbors", "4", "--ops-operators", "5"])
        self.assertEqual((args.ops_neighbors, args.ops_operators, args.ops_beta), (4, 5, 2.0))
        for bad in (["--ops-neighbors", "4"], ["--ops-operators", "5"], ["--ops-neighbors", "-1", "--ops-operators", "5"],
                    ["--ops-neighbors", "2", "--ops-operators", "2", "--ops-beta", "0"]):
            with self.subTest(bad=bad), patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                main.parse_args(["--transfer-model", "all", "--run-name", "x", *bad])


if __name__ == "__main__":
    unittest.main()
