import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image
from torch import nn
from torchvision.transforms import Compose, Resize, ToTensor

import config as cfg
from vae import autoencoder, main
from vae.generate_adversarial_image import generate_adversarial_image
from vae.loss import eot_loss, margin_loss, soft_penalty
from vae.utils import apply_perturbation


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


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name)
        self.images = self.path / "images"
        self.images.mkdir()
        for index in range(2):
            Image.new("RGB", (32, 32), (100, 150, 200)).save(
                self.images / f"{index:05d}_label2.png"
            )
        self.output = self.path / "output"
        config_patch = patch.multiple(
            cfg, LOG_INTERVAL=2, T=3, N=2, K=1, H=32, W=32, CROP_SIZE=16,
        )
        config_patch.start()
        self.addCleanup(config_patch.stop)

    def run_main(self, *extra):
        def load_classifier(name, device):
            model = nn.Sequential(
                nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 1000)
            ).to(device).eval().requires_grad_(False)
            return model, ToTensor(), "test-weights"

        with patch.object(autoencoder.AutoencoderKL, "from_pretrained", return_value=TinyVAE()), patch.object(
            main, "load_classifier", side_effect=load_classifier
        ):
            main.main([
                "--device", "cpu", "--data-dir", str(self.images),
                "--output-dir", str(self.output), "--run-name", "test", *extra,
            ])

    def test_progress_and_experiment_artifacts(self):
        console = io.StringIO()
        with patch("sys.stderr", console):
            self.run_main("--transfer-model", "resnet152", "--limit", "1")
        runs = list((self.output / "resnet50").iterdir())
        self.assertEqual(len(runs), 1)
        run = runs[0]
        text = (run / "run.log").read_text()
        for message in (
            "Starting experiment", "class_id=2", "VAE ready",
            "dtype=torch.float32", "Step 1/3 (pre-update)",
            "Step 2/3 (pre-update)", "Step 3/3 (pre-update)",
            f"eot_{cfg.OBJECTIVE}=", "penalty=", "pixel_linf=",
            "Applied latent smoothing after step 2", "Saved adversarial image",
            "Target results", "Experiment completed",
        ):
            self.assertIn(message, text)
            self.assertIn(message, console.getvalue())
        self.assertEqual(len(list((run / "images").glob("*.png"))), 1)
        manifest = json.loads((run / "run.json").read_text())
        self.assertEqual(manifest["status"], "completed")
        self.assertEqual(manifest["settings"]["steps"], 3)
        results = json.loads((run / "results.json").read_text())
        self.assertEqual(results["resnet152"]["total"], 1)
        self.assertEqual(
            len((run / "resnet152_predictions.csv").read_text().splitlines()), 2
        )

    def test_early_stop_when_enabled(self):
        # The tiny surrogate already misclassifies the image, so a threshold of 0 stops at step 1.
        self.run_main("--transfer-model", "resnet152", "--limit", "1", "--early-stop-margin", "0")
        run = next((self.output / "resnet50").iterdir())
        text = (run / "run.log").read_text()
        self.assertIn("Early stop at step 1/3", text)
        self.assertNotIn("Step 2/3 (pre-update)", text)
        self.assertEqual(json.loads((run / "run.json").read_text())["settings"]["early_stop_margin"], 0.0)

    def test_all_targets_and_all_images(self):
        self.run_main("--surrogate", "vgg16", "--transfer-model", "all")
        run = next((self.output / "vgg16").iterdir())
        self.assertEqual(len(list((run / "images").glob("*.png"))), 2)
        results = json.loads((run / "results.json").read_text())
        self.assertEqual(set(results), set(main.TARGETS))
        self.assertTrue(all(result["total"] == 2 for result in results.values()))

    def test_nonfinite_loss_logged_without_saving_or_evaluation(self):
        with patch("vae.generate_adversarial_image.eot_loss", return_value=torch.tensor(float("nan"))):
            with self.assertRaisesRegex(FloatingPointError, "step 1/3"):
                self.run_main("--transfer-model", "resnet50")
        run = next((self.output / "resnet50").iterdir())
        text = (run / "run.log").read_text()
        self.assertIn("Non-finite loss at step 1/3", text)
        self.assertIn("Experiment failed", text)
        self.assertNotIn("Saved adversarial image", text)
        self.assertEqual(list((run / "images").glob("*.png")), [])
        self.assertFalse((run / "results.json").exists())
        self.assertEqual(json.loads((run / "run.json").read_text())["status"], "failed")

    def test_lr_schedule_flag_reaches_attack_and_manifest(self):
        for extra, expected in (((), False), (("--lr-schedule",), True)):
            with self.subTest(extra=extra):
                captured = []

                def fake_attack(vae, surrogate, image, label, **settings):
                    captured.append(settings["lr_schedule"])
                    return Image.new("RGB", (cfg.W, cfg.H))

                shutil.rmtree(self.output, ignore_errors=True)
                with patch.object(main, "generate_adversarial_image", side_effect=fake_attack):
                    self.run_main("--transfer-model", "resnet50", "--limit", "1", *extra)
                self.assertEqual(captured, [expected])
                manifest = json.loads((self.output / "resnet50" / "test" / "run.json").read_text())
                self.assertIs(manifest["settings"]["lr_schedule"], expected)

    def test_linf_eps_flag_reaches_attack_and_manifest(self):
        for extra, expected in (((), None), (("--linf-eps", "8"), 8 / 255)):
            with self.subTest(extra=extra):
                captured = []

                def fake_attack(vae, surrogate, image, label, **settings):
                    captured.append(settings["linf_eps"])
                    return Image.new("RGB", (cfg.W, cfg.H))

                shutil.rmtree(self.output, ignore_errors=True)
                with patch.object(main, "generate_adversarial_image", side_effect=fake_attack):
                    self.run_main("--transfer-model", "resnet50", "--limit", "1", *extra)
                self.assertEqual(captured, [expected])
                manifest = json.loads((self.output / "resnet50" / "test" / "run.json").read_text())
                self.assertEqual(manifest["settings"]["linf_eps"], expected)

    def test_invalid_linf_eps(self):
        for value in ("0", "-4", "300"):
            with self.subTest(value=value), patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                main.parse_args(["--transfer-model", "all", "--run-name", "x", "--linf-eps", value])

    def test_invalid_cli_arguments(self):
        for args in (
            ["--transfer-model", "unknown"],
            ["--transfer-model", "all", "--limit", "0"],
        ):
            with patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                main.parse_args(args)


class MetricsTests(unittest.TestCase):
    def test_asr_excludes_existing_mistakes(self):
        metrics = main.calculate_metrics(100, 80, 20, 60)
        self.assertEqual(metrics["asr_pct"], 80)
        self.assertEqual(metrics["successful_attacks"], 80)
        self.assertEqual(metrics["clean_correct_asr_pct"], 75)
        self.assertEqual(metrics["adversarial_misclassification_rate_pct"], 80)

    def test_asr_undefined_when_no_clean_images_are_correct(self):
        metrics = main.calculate_metrics(2, 0, 0, 0)
        self.assertIsNone(metrics["clean_correct_asr_pct"])
        self.assertEqual(metrics["adversarial_misclassification_rate_pct"], 100)

    def test_target_predictions_and_saved_png_preprocessing(self):
        class Predictions(nn.Module):
            def forward(self, batch):
                return torch.tensor(
                    [[0., 0., 4.], [4., 0., 0.]]
                    if batch[0].mean() < 0.5
                    else [[4., 0., 0.], [4., 0., 0.]]
                )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            image_dir = path / "adversarial"
            image_dir.mkdir()
            samples = []
            for index, value in enumerate((0, 255)):
                original = path / f"{index}_label2.png"
                Image.new("RGB", (32, 32), (value,) * 3).save(original)
                Image.new("RGB", (32, 32)).save(image_dir / f"{original.stem}_adversarial.png")
                samples.append((original, 2))
            result = main.evaluate_target(
                Predictions(), Compose([Resize((32, 32)), ToTensor()]),
                samples, image_dir, path / "predictions.csv", "cpu"
            )
            self.assertEqual(result["clean_correct"], 1)
            self.assertEqual(result["adversarial_correct"], 0)
            self.assertEqual(result["successful_attacks_on_clean_correct"], 1)
            self.assertEqual(result["clean_correct_asr_pct"], 100)
            self.assertEqual(result["adversarial_misclassification_rate_pct"], 100)


class EotTransformTests(unittest.TestCase):
    def test_every_sample_composes_resize_interpolation_and_crop(self):
        image = torch.rand(1, 3, 256, 256, requires_grad=True)
        torch.manual_seed(0)
        views = [apply_perturbation(image, 224) for _ in range(200)]

        # Each sampled transform ends in a crop, so the classifier input size is fixed.
        for view in views:
            self.assertEqual(view.shape[-2:], (224, 224))
        # Resize, kernel and jitter are all resampled, so views must differ.
        signatures = {tuple(v.detach().flatten()[:8].tolist()) for v in views}
        self.assertGreater(len(signatures), 150)

        views[0].sum().backward()
        self.assertIsNotNone(image.grad)
        self.assertGreater(image.grad.abs().sum().item(), 0)

    def test_accepts_unbatched_and_degenerate_parameters(self):
        self.assertEqual(
            apply_perturbation(torch.rand(3, 256, 256), 224).shape, (3, 224, 224)
        )
        # Upscaling happens before the crop, so inputs below the crop size work.
        self.assertEqual(
            apply_perturbation(torch.rand(1, 3, 64, 64), 224).shape, (1, 3, 224, 224)
        )
        self.assertEqual(
            apply_perturbation(torch.rand(1, 3, 256, 256), 224, max_scale=0, jitter=0).shape,
            (1, 3, 224, 224),
        )
        with self.assertRaises(ValueError):
            apply_perturbation(torch.rand(256, 256), 224)

    def test_penalty_gradient_survives_out_of_range_pixels(self):
        decoded = torch.tensor([-1.4, 0.0, 1.4], requires_grad=True)
        adversarial = decoded / 2 + 0.5

        # Algorithm 1 keeps the raw decoder output, so violations stay visible.
        self.assertTrue(
            torch.allclose(adversarial, torch.tensor([-0.2, 0.5, 1.2]), atol=1e-6)
        )
        soft_penalty(adversarial, torch.full((3,), 0.5), 16 / 255).backward()
        # A clamp here would zero both out-of-range gradients.
        assert decoded.grad is not None
        self.assertLess(decoded.grad[0].item(), 0)
        self.assertGreater(decoded.grad[2].item(), 0)


class PaperPenaltyTests(unittest.TestCase):
    def test_paper_penalty_threshold_and_gradients_in_pixel_and_latent_modes(self):
        for latent_mode in (False, True):
            with self.subTest(latent_mode=latent_mode):
                adversarial = torch.tensor(
                    [-0.5, -0.25, -0.125, 0.0, 0.125, 0.25, 0.75],
                    requires_grad=True,
                )
                original = torch.zeros_like(adversarial)
                if latent_mode:
                    penalty = soft_penalty(
                        epsilon=0.25, norm="paper", latent_mode=True,
                        adversarial_latent_vector=adversarial,
                        original_latent_vector=original,
                    )
                else:
                    penalty = soft_penalty(adversarial, original, 0.25, norm="paper")
                self.assertAlmostEqual(penalty.item(), 0.75 / 7)
                penalty.backward()
                torch.testing.assert_close(
                    adversarial.grad,
                    torch.tensor([-1 / 7, 0.0, 0.0, 0.0, 0.0, 0.0, 1 / 7]),
                )

    def test_paper_penalty_is_zero_within_budget(self):
        adversarial = torch.tensor([-0.125, 0.0, 0.25], requires_grad=True)
        penalty = soft_penalty(adversarial, torch.zeros_like(adversarial), 0.25, norm="paper")
        self.assertEqual(penalty.item(), 0.0)
        penalty.backward()
        torch.testing.assert_close(adversarial.grad, torch.zeros_like(adversarial))

    def test_cli_accepts_paper_penalty_and_keeps_existing_options(self):
        for norm in ("paper", "l1", "l2", "none"):
            with self.subTest(norm=norm):
                args = main.parse_args([
                    "--transfer-model", "resnet50", "--run-name", "penalty-test",
                    "--penalty-norm", norm,
                ])
                self.assertEqual(args.penalty_norm, norm)


class MarginLossTests(unittest.TestCase):
    def test_negated_cw_margin_is_maximized_and_capped_by_kappa(self):
        # Class 1 is correct and leads by 3 logits, so the margin is negative.
        logits = torch.tensor([[1.0, 5.0, 2.0]])
        label = torch.tensor([1])
        self.assertAlmostEqual(margin_loss(logits, label, 0.0).item(), -3.0, places=5)

        # Once a competitor leads by more than kappa the objective saturates.
        beaten = torch.tensor([[1.0, 2.0, 9.0]])
        self.assertAlmostEqual(margin_loss(beaten, label, 2.0).item(), 2.0, places=5)
        self.assertAlmostEqual(margin_loss(beaten, label, 0.0).item(), 0.0, places=5)

    def test_gradient_pushes_true_logit_down_and_runner_up_up(self):
        logits = torch.tensor([[1.0, 5.0, 2.0]], requires_grad=True)
        # The caller maximizes, so it descends the negation.
        (-margin_loss(logits, torch.tensor([1]), 0.0)).backward()
        assert logits.grad is not None
        self.assertGreater(logits.grad[0, 1].item(), 0)  # suppress true class
        self.assertLess(logits.grad[0, 2].item(), 0)  # promote best competitor
        self.assertEqual(logits.grad[0, 0].item(), 0)  # ignore the rest

    def test_eot_loss_dispatches_and_validates_objective(self):
        model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 224 * 224, 4))
        image = torch.rand(1, 3, 256, 256)
        label = torch.tensor([2])
        args = (image, label, model, 2, 224, cfg.IMAGENET_MEAN, cfg.IMAGENET_STD)

        torch.manual_seed(0)
        margin = eot_loss(*args, "margin", 0.0)
        torch.manual_seed(0)
        cross_entropy = eot_loss(*args, "ce")
        self.assertNotAlmostEqual(margin.item(), cross_entropy.item())
        self.assertLessEqual(margin.item(), 0.0)  # kappa=0 caps the objective
        self.assertGreater(cross_entropy.item(), 0.0)

        with self.assertRaises(ValueError):
            eot_loss(*args, "hinge")

    def test_margin_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            margin_loss(torch.rand(3), torch.tensor([0]))
        with self.assertRaises(ValueError):
            margin_loss(torch.rand(1, 1), torch.tensor([0]))
        with self.assertRaises(ValueError):
            margin_loss(torch.rand(1, 3), torch.tensor([0]), kappa=-1.0)


class SingleImageTests(unittest.TestCase):
    def test_distance_feedback_controls_adam_step_without_extra_latent_update(self):
        adam = torch.optim.Adam
        for distances, expected_rates in (
            ([0.0, 0.2, 0.1, 0.1], [0.1, 0.09, 0.099, 0.099]),
            ([index / 100 for index in range(32)],
             [0.1 * max(0.1, 0.9 ** index) for index in range(32)]),
            ([index / 100 for index in range(31, -1, -1)],
             [0.1 * min(10.0, 1.1 ** index) for index in range(32)]),
        ):
            with self.subTest(distances=distances):
                rates = []
                updates = []
                decoded_latents = []

                class RecordingAdam(adam):
                    def step(self, closure=None):
                        rates.append(self.param_groups[0]["lr"])
                        result = super().step(closure)
                        updates.append(self.param_groups[0]["params"][0].detach().clone())
                        return result

                def decode(latent, return_dict=False):
                    index = len(decoded_latents)
                    decoded_latents.append(latent.detach().clone())
                    distance = distances[min(index, len(distances) - 1)]
                    output = nn.functional.interpolate(latent - latent.detach(), size=(32, 32))
                    return (output + (2 * distance - 1),)

                vae = TinyVAE()
                with patch("vae.generate_adversarial_image.torch.optim.Adam", RecordingAdam), patch.object(
                    vae, "decode", side_effect=decode
                ), patch(
                    "vae.generate_adversarial_image.eot_loss",
                    side_effect=lambda image, *args: image.sum(),
                ), patch(
                    "vae.generate_adversarial_image.soft_penalty", return_value=torch.tensor(0.0)
                ):
                    generate_adversarial_image(
                        vae, nn.Identity(), Image.new("RGB", (32, 32)), 2,
                        steps=len(distances), k=1, epsilon=8 / 255, penalty_weight=10,
                        learning_rate=0.1, smoothing_interval=len(distances) + 1,
                        kernel_size=3, sigma=0.5, width=32, height=32, crop_size=16,
                        mean=cfg.IMAGENET_MEAN, std=cfg.IMAGENET_STD,
                        lr_schedule=True, log_interval=len(distances),
                    )

                for actual, expected in zip(rates, expected_rates, strict=True):
                    self.assertAlmostEqual(actual, expected)
                for decoded, updated in zip(decoded_latents[1:], updates, strict=True):
                    torch.testing.assert_close(decoded, updated)

    def test_learning_rate_constant_without_schedule(self):
        rates = []

        class RecordingAdam(torch.optim.Adam):
            def step(self, closure=None):
                rates.append(self.param_groups[0]["lr"])
                return super().step(closure)

        distances = iter([0.0, 0.3, 0.1, 0.5, 0.2])

        def decode(latent, return_dict=False):
            output = nn.functional.interpolate(latent - latent.detach(), size=(32, 32))
            return (output + (2 * next(distances, 0.2) - 1),)

        vae = TinyVAE()
        with patch("vae.generate_adversarial_image.torch.optim.Adam", RecordingAdam), patch.object(
            vae, "decode", side_effect=decode
        ), patch(
            "vae.generate_adversarial_image.eot_loss", side_effect=lambda image, *args: image.sum(),
        ), patch(
            "vae.generate_adversarial_image.soft_penalty", return_value=torch.tensor(0.0)
        ):
            generate_adversarial_image(
                vae, nn.Identity(), Image.new("RGB", (32, 32)), 2,
                steps=4, k=1, epsilon=8 / 255, penalty_weight=10,
                learning_rate=0.1, smoothing_interval=5, kernel_size=3, sigma=0.5,
                width=32, height=32, crop_size=16,
                mean=cfg.IMAGENET_MEAN, std=cfg.IMAGENET_STD, log_interval=4,
            )
        self.assertEqual(rates, [0.1] * 4)

    def test_function_uses_passed_models_and_settings_without_saving(self):
        image = Image.new("RGB", (32, 32), (100, 150, 200))
        vae = TinyVAE()
        surrogate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 1000)
        )
        with patch.object(vae, "decode", wraps=vae.decode) as decode:
            result = generate_adversarial_image(
                vae, surrogate, image, 2,
                steps=2, k=1, epsilon=8 / 255, penalty_weight=10,
                learning_rate=0.1, smoothing_interval=2, kernel_size=3,
                sigma=0.5, width=32, height=32, crop_size=16,
                mean=cfg.IMAGENET_MEAN, std=cfg.IMAGENET_STD, log_interval=1,
            )
        self.assertIsInstance(result, Image.Image)
        self.assertEqual(result.size, (32, 32))
        self.assertEqual(result.mode, "RGB")
        self.assertEqual(decode.call_count, 3)
        self.assertFalse(vae.training)
        self.assertFalse(surrogate.training)
        self.assertTrue(all(parameter.grad is None for parameter in surrogate.parameters()))




class LinfBudgetTests(unittest.TestCase):
    def attack(self, linf_eps, seen):
        def loss(image, *args):
            seen.append(image.detach().clone())
            return image.sum() * 100  # pushes every pixel up, far past any budget

        clean = Image.new("RGB", (32, 32), (100, 150, 200))
        with patch("vae.generate_adversarial_image.eot_loss", side_effect=loss), patch(
            "vae.generate_adversarial_image.soft_penalty", return_value=torch.tensor(0.0)
        ):
            output = generate_adversarial_image(
                TinyVAE(), nn.Identity(), clean, 2,
                steps=5, k=1, epsilon=8 / 255, penalty_weight=0, learning_rate=1.0,
                smoothing_interval=10, kernel_size=3, sigma=0.5, width=32, height=32,
                crop_size=16, mean=cfg.IMAGENET_MEAN, std=cfg.IMAGENET_STD,
                log_interval=5, linf_eps=linf_eps,
            )
        return clean, output

    def test_budget_holds_in_the_loss_and_in_the_saved_image(self):
        for eps in (4, 8, 16):
            with self.subTest(eps=eps):
                seen = []
                clean, output = self.attack(eps / 255, seen)
                x0 = ToTensor()(clean)
                for image in seen:  # every loss evaluation sees an in-budget image
                    self.assertLessEqual((image[0] - x0).abs().max().item(), eps / 255 + 1e-6)
                delta = torch.tensor(
                    __import__("numpy").asarray(output, dtype="int16")
                    - __import__("numpy").asarray(clean, dtype="int16")
                )
                self.assertLessEqual(delta.abs().max().item(), eps)
                self.assertGreater(delta.abs().max().item(), 0)  # the attack still moved

    def test_default_is_unconstrained(self):
        seen = []
        clean, _ = self.attack(None, seen)
        self.assertGreater((seen[-1][0] - ToTensor()(clean)).abs().max().item(), 16 / 255)

    def test_rejects_invalid_budget(self):
        with self.assertRaises(ValueError):
            self.attack(0.0, [])

if __name__ == "__main__":
    unittest.main()
