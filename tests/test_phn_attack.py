import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision.transforms import ToTensor

import config as cfg
from phn_attack.objectives import ObjectiveSettings, attack_loss, objective_vector, penalty_loss
from phn_attack import evaluate, train
from vae import autoencoder
from phn_attack.model import RayHypernet, apply_target
from phn_attack.rays import ray_grid, sample_ray


class TinyVAE(nn.Module):
    dtype = torch.float32

    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))

    def encode(self, image, return_dict=False):
        latent = nn.functional.avg_pool2d(image.float(), 8)
        return (SimpleNamespace(mode=lambda: latent),)

    def decode(self, latent, return_dict=False):
        return (nn.functional.interpolate(latent, size=(32, 32)).tanh(),)


def tiny_classifier(name, device):
    model = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 1000))
    return model.to(device).eval().requires_grad_(False), ToTensor(), "test-weights"


class RayTests(unittest.TestCase):
    def test_grid_sums_to_one_and_is_ordered(self):
        grid = ray_grid(5, 0.1)
        self.assertEqual(len(grid), 5)
        self.assertTrue(all(abs(a + b - 1) < 1e-9 for a, b in grid))
        self.assertAlmostEqual(grid[0][1], 0.1)
        self.assertAlmostEqual(grid[-1][1], 0.9)

    def test_sampled_ray_on_simplex_and_away_from_corners(self):
        for _ in range(50):
            ray = sample_ray(0.2, "cpu")
            self.assertAlmostEqual(float(ray.sum()), 1.0, places=5)
            self.assertGreaterEqual(float(ray.min()), 0.0099)


class ObjectiveTests(unittest.TestCase):
    def setUp(self):
        self.surrogate = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 1000)).eval()
        self.surrogate.requires_grad_(False)
        self.image = torch.rand(3, 3, 32, 32)
        self.labels = torch.tensor([1, 2, 3])
        self.settings = ObjectiveSettings(k=1, crop_size=16)

    def test_both_losses_non_negative_for_both_objectives(self):
        for objective, kappa in (("margin", 0.0), ("margin", 5.0), ("ce", 0.0)):
            settings = ObjectiveSettings(k=1, crop_size=16, objective=objective, kappa=kappa)
            for _ in range(5):
                loss = attack_loss(torch.rand(3, 3, 32, 32), self.labels, self.surrogate, settings)
                self.assertGreaterEqual(float(loss), 0.0, (objective, kappa))

    def test_penalty_is_per_image_not_batch_scaled(self):
        original = torch.zeros(4, 3, 8, 8)
        adversarial = original + 0.1
        z = torch.zeros(4, 4, 2, 2)
        one = penalty_loss(adversarial[:1], original[:1], z[:1], z[:1], self.settings)
        four = penalty_loss(adversarial, original, z, z, self.settings)
        self.assertAlmostEqual(float(one), float(four), places=5)

    def test_none_penalty_rejected_and_vector_shape(self):
        z = torch.zeros(3, 4, 2, 2)
        with self.assertRaises(ValueError):
            penalty_loss(self.image, self.image, z, z, ObjectiveSettings(penalty_norm="none"))
        vector = objective_vector(self.image, self.image, z, z, self.labels, self.surrogate, self.settings)
        self.assertEqual(tuple(vector.shape), (2,))


class ModelTests(unittest.TestCase):
    def test_starts_near_identity_and_depends_on_ray(self):
        hnet = RayHypernet(latent_channels=4, channels=8, hidden=16)
        z = torch.randn(2, 4, 8, 8)
        a = apply_target(z, hnet(torch.tensor([0.9, 0.1])))
        b = apply_target(z, hnet(torch.tensor([0.1, 0.9])))
        self.assertEqual(a.shape, z.shape)
        self.assertLess(float((a - z).abs().mean()), 0.1)
        self.assertFalse(torch.equal(a, b))


    def test_max_delta_bounds_the_residual(self):
        hnet = RayHypernet(latent_channels=4, channels=8, hidden=16)
        z = torch.zeros(1, 4, 8, 8) + 5.0
        weights = {k: v * 1e4 for k, v in hnet(torch.tensor([0.5, 0.5])).items()}  # force a huge residual
        unbounded = apply_target(z, weights)
        bounded = apply_target(z, weights, max_delta=20.0)
        self.assertGreater(float((unbounded - z).abs().max()), 1000)
        self.assertLessEqual(float((bounded - z).abs().max()), 20.0 + 1e-4)
        with self.assertRaises(ValueError):
            RayHypernet(max_delta=0.0)

    def test_old_checkpoints_without_max_delta_stay_unbounded(self):
        self.assertIsNone(RayHypernet(latent_channels=4, channels=8, hidden=16).max_delta)


class TrainEvaluateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.train_dir, self.eval_dir, self.out = root / "train", root / "eval", root / "out"
        for directory, names in ((self.train_dir, ("t0", "t1", "t2", "t3")), (self.eval_dir, ("e0", "e1"))):
            directory.mkdir()
            for i, name in enumerate(names):
                array = np.random.default_rng(i).integers(0, 255, (32, 32, 3), dtype=np.uint8)
                Image.fromarray(array).save(directory / f"{name}_label2.png")
        patcher = patch.multiple(cfg, LOG_INTERVAL=2, H=32, W=32, CROP_SIZE=16, K=1)
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_train(self, solver, *extra, train_dir=None):
        with patch.object(autoencoder.AutoencoderKL, "from_pretrained", return_value=TinyVAE()), patch.object(
            train, "load_classifier", side_effect=tiny_classifier
        ):
            train.main([
                "--solver", solver, "--run-name", f"r_{solver}", "--device", "cpu",
                "--train-dir", str(train_dir or self.train_dir), "--data-dir", str(self.eval_dir),
                "--output-dir", str(self.out), "--iterations", "4", "--batch-size", "2",
                "--workers", "0", "--log-interval", "2", "--latent-channels", "3",
                "--channels", "4", "--hidden", "8", "--k", "1", *extra,
            ])

    def test_both_solvers_train_and_move_weights(self):
        for solver in ("ls", "epo"):
            with self.subTest(solver=solver):
                self.run_train(solver)
                run = self.out / "phn" / f"r_{solver}"
                manifest = json.loads((run / "phn_run.json").read_text())
                self.assertEqual(manifest["status"], "completed")
                self.assertEqual(manifest["skipped_steps"], 0)
                rows = (run / "train_log.csv").read_text().splitlines()
                self.assertEqual(len(rows), 1 + 3)  # header + steps 1, 2, 4
                state = torch.load(run / "hnet.pt")["state_dict"]
                fresh = RayHypernet(3, 4, 8).state_dict()
                self.assertTrue(any(not torch.equal(state[k], fresh[k]) for k in state))

    def test_non_finite_step_is_skipped_not_fatal(self):
        real, calls = train.objective_vector, []

        def flaky(*args, **kwargs):
            calls.append(1)
            return torch.tensor([float("nan"), float("nan")]) if len(calls) == 2 else real(*args, **kwargs)

        with patch.object(train, "objective_vector", side_effect=flaky):
            self.run_train("ls")
        manifest = json.loads((self.out / "phn" / "r_ls" / "phn_run.json").read_text())
        self.assertEqual(manifest["status"], "completed")
        self.assertEqual(manifest["skipped_steps"], 1)
        self.assertTrue((self.out / "phn" / "r_ls" / "hnet.pt").exists())

    def test_aborts_after_too_many_consecutive_skips(self):
        with patch.object(train, "objective_vector", return_value=torch.tensor([float("nan")] * 2)):
            with self.assertRaisesRegex(FloatingPointError, "consecutive"):
                self.run_train("ls", "--max-skips", "3")
        manifest = json.loads((self.out / "phn" / "r_ls" / "phn_run.json").read_text())
        self.assertEqual(manifest["status"], "failed")

    def test_max_delta_saved_in_checkpoint(self):
        self.run_train("ls", "--max-delta", "7.5")
        config = torch.load(self.out / "phn" / "r_ls" / "hnet.pt")["config"]
        self.assertEqual(config["max_delta"], 7.5)

    def test_refuses_overlap_with_evaluation_images(self):
        with self.assertRaisesRegex(ValueError, "also evaluation images"):
            self.run_train("ls", train_dir=self.eval_dir)
        self.assertFalse((self.out / "phn" / "r_ls" / "hnet.pt").exists())

    def test_evaluate_writes_front(self):
        self.run_train("ls")
        with patch.object(autoencoder.AutoencoderKL, "from_pretrained", return_value=TinyVAE()), patch.object(
            evaluate, "load_classifier", side_effect=tiny_classifier
        ):
            evaluate.main([
                "--run-name", "r_ls", "--device", "cpu", "--output-dir", str(self.out),
                "--data-dir", str(self.eval_dir), "--n-rays", "3", "--transfer-model", "resnet50",
                "--batch-size", "1",
            ])
        front = json.loads((self.out / "phn" / "r_ls" / "front.json").read_text())
        self.assertEqual(front["solver"], "ls")
        self.assertEqual(len(front["front"]), 3)
        self.assertEqual(len(list((self.out / "phn" / "r_ls" / "rays" / "ray_00" / "images").glob("*.png"))), 2)
        self.assertAlmostEqual(front["front"][0]["ray_penalty"], 0.05)


if __name__ == "__main__":
    unittest.main()
