import argparse
import csv
import json
import logging
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import torch
from PIL import Image
from torch import Tensor, nn
from tqdm.auto import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

import config as cfg
from vae.autoencoder import load_vae
from vae.bpa import apply_bpa
from vae.generate_adversarial_image import AttackSettings, generate_adversarial_image
from models import SURROGATES, TARGETS, load_classifier


logger = logging.getLogger("vae_experiment")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate LTA images and evaluate transfer.")
    parser.add_argument("--surrogate", choices=SURROGATES, default="resnet50")
    parser.add_argument(
        "--transfer-model", choices=(*TARGETS, "all"), required=True,
        help="Evaluate one paper target or all nine (including the surrogate).",
    )
    parser.add_argument(
        "--run-name", required=True,
        help="Name of this run; used as the run directory name under <output-dir>/<surrogate>/.",
    )
    parser.add_argument("--limit", type=int, help="Process only the first N sorted images.")
    parser.add_argument("--data-dir", type=Path, default=cfg.IMAGENET_DIR)
    parser.add_argument("--output-dir", type=Path, default=cfg.OUTPUT_DIR)
    parser.add_argument("--device", default=cfg.DEVICE)
    parser.add_argument(
        "--vae", default=cfg.VAE_MODEL,
        help="Hugging Face repo of the diffusers AutoencoderKL (loaded from its 'vae' subfolder), "
        "e.g. stabilityai/stable-diffusion-3.5-medium. Default: config.VAE_MODEL (SD-1.5).",
    )
    parser.add_argument(
        "--objective", choices=("margin", "ce"), default=cfg.OBJECTIVE,
        help="Surrogate objective: untargeted CW margin (default) or cross-entropy (paper).",
    )
    parser.add_argument(
        "--kappa", type=float, default=cfg.KAPPA,
        help="Margin confidence in logits; ignored unless --objective margin.",
    )
    parser.add_argument(
        "--penalty-norm", choices=("l2", "l1", "paper", "none"), default=cfg.PENALTY_NORM,
        help="Soft penalty: L2 (default), L1, paper (mean ReLU of absolute difference "
        "minus epsilon), or none (no penalty).",
    )
    parser.add_argument(
        "--latent-mode", action="store_true",
        help="Compute the soft penalty between the adversarial and original latent vectors instead of images.",
    )
    parser.add_argument(
        "--lr-schedule", action="store_true",
        help="Scale the learning rate by gamma each step: x0.9 when the mean pixel "
        "distance grows, x1.1 when it shrinks, clamped to [0.1, 10]. Default: constant rate.",
    )
    parser.add_argument(
        "--ops-neighbors", type=int, default=0,
        help="OPS-style gradient: number of noised neighbours per step (0 = off, default; use with --ops-operators).",
    )
    parser.add_argument(
        "--ops-operators", type=int, default=0,
        help="OPS-style gradient: random operator chains per neighbour (0 = off, default).",
    )
    parser.add_argument("--ops-beta", type=float, default=2.0, help="OPS noise radius scale: beta * eps * {0.25..1.5}.")
    parser.add_argument("--ops-batch-size", type=int, default=32, help="Images per surrogate batch in the OPS gradient.")
    parser.add_argument(
        "--penalty-weight", type=float, default=None,
        help="Weight of the soft penalty in the loss (default: config.LAMBDA).",
    )
    parser.add_argument(
        "--steps", type=int, default=None,
        help="Adam optimization steps per image (default: config.T).",
    )
    parser.add_argument(
        "--linf-eps", type=float, default=None,
        help="Enforce an L-inf budget (0-255 scale, e.g. 8 or 16) inside the optimization: "
        "the loss is computed on x0 + clip(D(z) - D(z0), -eps, eps) every step (straight-through "
        "gradient, see --bound) and the saved PNG satisfies max|x_adv - x0| <= eps. "
        "Default: off (original unconstrained attack).",
    )
    parser.add_argument(
        "--bound", choices=("hard", "soft"), default="hard",
        help="How --linf-eps is enforced in the loop: hard (default) = hard clip to ±eps with a "
        "straight-through gradient; soft = soft clip eps*tanh(change/eps), the old bound used by every run "
        "made before the hard clip was added (it only reaches about half the budget).",
    )
    parser.add_argument(
        "--backward", choices=("none", "bpa"), default="none",
        help="Surrogate backward pass: none (exact gradient, default) or bpa (BPA, NeurIPS 2023: "
        "SiLU-derivative ReLU in layer3[1:]/layer4 and softmax max-pool gradient; ResNet surrogates only). "
        "The forward pass is unchanged.",
    )
    parser.add_argument("--bpa-temperature", type=float, default=10.0, help="BPA max-pool softmax temperature.")
    parser.add_argument(
        "--early-stop-margin", type=float, default=None,
        help="Optional early stopping: end an image's optimization once the surrogate (evaluation preprocessing, "
        "8-bit image, no EOT/OPS) has margin best-wrong minus true logit above this value (0 = as soon as it is "
        "misclassified). Default: off, every image runs all --steps.",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Reuse an existing run directory and skip images that were already generated.",
    )
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if (
        not args.run_name.strip()
        or args.run_name in {".", ".."}
        or "/" in args.run_name
        or "\\" in args.run_name
    ):
        parser.error("--run-name must be a non-empty name without path separators")
    if args.kappa < 0:
        parser.error("--kappa must be non-negative")
    if args.ops_neighbors < 0 or args.ops_operators < 0 or (args.ops_neighbors > 0) != (args.ops_operators > 0):
        parser.error("--ops-neighbors and --ops-operators must both be positive (OPS on) or both 0 (off)")
    if args.ops_beta <= 0 or args.ops_batch_size <= 0:
        parser.error("--ops-beta and --ops-batch-size must be positive")
    if args.penalty_weight is not None and args.penalty_weight < 0:
        parser.error("--penalty-weight must be non-negative")
    if args.steps is not None and args.steps <= 0:
        parser.error("--steps must be positive")
    if args.backward == "bpa" and not args.surrogate.startswith("resnet"):
        parser.error("--backward bpa supports ResNet surrogates only")
    if args.bpa_temperature <= 0:
        parser.error("--bpa-temperature must be positive")
    if args.linf_eps is not None and not 0 < args.linf_eps <= 255:
        parser.error("--linf-eps must be in (0, 255]")
    return args


def calculate_metrics(
    total: int, clean_correct: int, adversarial_correct: int, successful_attacks: int
) -> dict[str, int | float | None]:
    if total <= 0:
        raise ValueError("Cannot calculate metrics for an empty evaluation.")
    return {
        "total": total,
        "clean_correct": clean_correct,
        "adversarial_correct": adversarial_correct,
        "successful_attacks": total - adversarial_correct,
        "asr_pct": 100 * (total - adversarial_correct) / total,
        "successful_attacks_on_clean_correct": successful_attacks,
        "clean_accuracy_pct": 100 * clean_correct / total,
        "adversarial_accuracy_pct": 100 * adversarial_correct / total,
        "adversarial_misclassification_rate_pct": 100 * (total - adversarial_correct) / total,
        "clean_correct_asr_pct": (
            100 * successful_attacks / clean_correct if clean_correct else None
        ),
    }


def evaluate_target(
    model: nn.Module,
    preprocessing: Callable[[Image.Image], Tensor],
    samples: list[tuple[Path, int]],
    image_dir: Path,
    prediction_path: Path,
    device: str,
) -> dict[str, int | float | None]:
    clean_correct = adversarial_correct = successful = 0
    with prediction_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow((
            "image", "label", "clean_prediction", "adversarial_prediction",
            "attack_success", "success_on_clean_correct",
        ))
        with torch.inference_mode():
            progress = tqdm(
                samples, desc=f"Evaluating {prediction_path.stem.removesuffix('_predictions')}",
                unit="image", dynamic_ncols=True, disable=None,
            )
            for index, (path, label) in enumerate(progress, 1):
                with Image.open(path) as source:
                    clean = source.convert("RGB").resize((cfg.W, cfg.H))
                with Image.open(image_dir / f"{path.stem}_adversarial.png") as source:
                    adversarial = source.convert("RGB")
                # Evaluate saved PNGs, with identical weight-specific transforms on both inputs.
                batch = torch.stack((preprocessing(clean), preprocessing(adversarial))).to(device)
                logits = model(batch)
                if not torch.isfinite(logits).all().item():
                    raise FloatingPointError(f"Non-finite target logits for {path.name}.")
                clean_prediction, adversarial_prediction = logits.argmax(dim=1).tolist()
                was_correct = clean_prediction == label
                is_correct = adversarial_prediction == label
                attack_success = was_correct and not is_correct
                clean_correct += int(was_correct)
                adversarial_correct += int(is_correct)
                successful += int(attack_success)
                writer.writerow((
                    path.name, label, clean_prediction, adversarial_prediction,
                    not is_correct, attack_success,
                ))
                if index == 1 or index % cfg.LOG_INTERVAL == 0 or index == len(samples):
                    logger.info("Evaluation progress | %d/%d", index, len(samples))
    return calculate_metrics(len(samples), clean_correct, adversarial_correct, successful)


def write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_experiment(args: argparse.Namespace, run_dir: Path) -> None:
    started = time.perf_counter()
    if cfg.LOG_INTERVAL <= 0:
        raise ValueError("LOG_INTERVAL must be positive.")
    paths = sorted(path for path in args.data_dir.glob("*_label*.png") if path.is_file())
    if not paths:
        raise FileNotFoundError(f"No ImageNet images found in {args.data_dir}")
    if args.limit is not None:
        paths = paths[:args.limit]
    samples = []
    for path in paths:
        label = int(path.stem.rsplit("_label", 1)[1])
        if not 0 <= label < 1000:
            raise ValueError(f"Invalid ImageNet-1K class ID in {path.name}")
        samples.append((path, label))
    targets = list(TARGETS) if args.transfer_model == "all" else [args.transfer_model]
    settings: AttackSettings = {
        "steps": args.steps if args.steps is not None else cfg.T, "k": cfg.K, "epsilon": cfg.EPSILON,
        "penalty_weight": args.penalty_weight if args.penalty_weight is not None else cfg.LAMBDA, "learning_rate": cfg.LR,
        "smoothing_interval": cfg.N, "kernel_size": cfg.SMOOTH_KERNEL_SIZE,
        "sigma": cfg.SMOOTH_SIGMA, "width": cfg.W, "height": cfg.H,
        "crop_size": cfg.CROP_SIZE, "mean": cfg.IMAGENET_MEAN,
        "std": cfg.IMAGENET_STD, "objective": args.objective,
        "kappa": args.kappa, "penalty_norm": args.penalty_norm,
        "latent_mode": args.latent_mode,
        "lr_schedule": args.lr_schedule,
        "log_interval": cfg.LOG_INTERVAL,
        "linf_eps": None if args.linf_eps is None else args.linf_eps / 255,
        "ops_neighbors": args.ops_neighbors, "ops_operators": args.ops_operators,
        "ops_beta": args.ops_beta, "ops_batch_size": args.ops_batch_size,
        "early_stop_margin": args.early_stop_margin,
        "bound": args.bound,
    }
    manifest = {
        "status": "running", "run_name": args.run_name, "surrogate": args.surrogate, "targets": targets,
        "seed": cfg.SEED, "device": args.device, "vae": cfg.VAE_MODEL,
        "vae_dtype": "float16", "latent_dtype": "float32",
        "settings": settings,
        "backward": {"method": args.backward, **({"temperature": args.bpa_temperature} if args.backward == "bpa" else {})},
        "dataset": str(args.data_dir.resolve()),
        "images": [path.name for path, _ in samples],
        "evaluation": "Saved PNGs; clean images resized to attack resolution; weight-specific preprocessing for both.",
        "metrics": {
            "asr_pct": "100 * adversarial wrong / all attack attempts (untargeted).",
            "clean_correct_asr_pct": "100 * (clean correct AND adversarial wrong) / clean correct; null if no clean correct.",
            "adversarial_misclassification_rate_pct": "100 * adversarial wrong / all evaluated images.",
        },
    }
    write_json(run_dir / "run.json", manifest)
    logger.info(
        "Starting experiment | surrogate=%s | targets=%s | images=%d | seed=%d",
        args.surrogate, targets, len(samples), cfg.SEED,
    )
    logger.info("Attack settings | %s", settings)
    torch.manual_seed(cfg.SEED)
    image_dir = run_dir / "images"
    image_dir.mkdir(exist_ok=args.resume)
    logger.info("Loading VAE | model=%s", cfg.VAE_MODEL)
    vae = load_vae(args.device)
    logger.info("VAE ready | dtype=%s", vae.dtype)
    surrogate, surrogate_preprocessing, weights = load_classifier(args.surrogate, args.device)
    # Early stopping checks the image the way the surrogate is evaluated. torchvision's transforms
    # accept tensor batches; timm's PIL pipelines do not, so those fall back to the attack's own view.
    early_stop_view = surrogate_preprocessing if isinstance(surrogate_preprocessing, nn.Module) else None
    if args.backward == "bpa":
        apply_bpa(surrogate, args.bpa_temperature)
        logger.info("BPA backward pass | maxpool temperature=%.1f | SiLU-derivative ReLU in layer3[1:], layer4",
                    args.bpa_temperature)
    manifest["surrogate_weights"] = weights
    write_json(run_dir / "run.json", manifest)
    progress = tqdm(
        samples, desc=f"Generating ({args.surrogate})",
        unit="image", dynamic_ncols=True, disable=None,
    )
    for index, (path, label) in enumerate(progress, 1):
        output_path = image_dir / f"{path.stem}_adversarial.png"
        if args.resume and output_path.exists():
            logger.info("Skipping existing image %d/%d | path=%s", index, len(samples), output_path)
            continue
        logger.info("Generating image %d/%d | input=%s | class_id=%d", index, len(samples), path.name, label)
        with Image.open(path) as source:
            adversarial = generate_adversarial_image(vae, surrogate, source, label, **settings,
                                                     early_stop_view=early_stop_view)
        # Write atomically so an interrupted run never leaves a truncated PNG to be skipped.
        temp_path = output_path.with_name(output_path.name + ".tmp")
        adversarial.save(temp_path, format="PNG")
        temp_path.replace(output_path)
        logger.info("Saved adversarial image | path=%s", output_path)
    del surrogate, vae
    if str(args.device).startswith("cuda"):
        torch.cuda.empty_cache()

    results = {}
    for name in targets:
        logger.info("Evaluating target | model=%s", name)
        model, preprocessing, weights = load_classifier(name, args.device)
        metrics = evaluate_target(
            model, preprocessing, samples, image_dir,
            run_dir / f"{name}_predictions.csv", args.device,
        )
        results[name] = {"weights": weights, "preprocessing": str(preprocessing), **metrics}
        write_json(run_dir / "results.json", results)
        logger.info("Target results | model=%s | %s", name, metrics)
        del model
        if str(args.device).startswith("cuda"):
            torch.cuda.empty_cache()
    manifest["status"] = "completed"
    manifest["elapsed_seconds"] = time.perf_counter() - started
    write_json(run_dir / "run.json", manifest)
    logger.info("Experiment completed | elapsed=%.1fs | results=%s", manifest["elapsed_seconds"], run_dir / "results.json")


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    cfg.VAE_MODEL = args.vae
    run_dir = args.output_dir / args.surrogate / args.run_name
    run_dir.mkdir(parents=True, exist_ok=args.resume)
    handlers = [logging.StreamHandler(), logging.FileHandler(run_dir / "run.log", encoding="utf-8")]
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in handlers:
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    try:
        with logging_redirect_tqdm(loggers=[logger]):
            run_experiment(args, run_dir)
    except (Exception, KeyboardInterrupt):
        logger.exception("Experiment failed | run=%s", run_dir)
        manifest_path = run_dir / "run.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            manifest["status"] = "failed"
            write_json(manifest_path, manifest)
        raise
    finally:
        for handler in handlers:
            logger.removeHandler(handler)
            handler.close()


if __name__ == "__main__":
    main()
