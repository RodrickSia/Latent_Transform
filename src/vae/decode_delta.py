"""Decode the latent perturbation on its own: what does D(z' - z0) look like?

    uv run python -m vae.decode_delta --run resnet50_margin_kappa9999_l1_pixel --n 6

Latents are not saved by main.py, so each image is re-attacked with the run's saved
settings (run.json) and seed. z' is captured from the attack's final vae.decode call;
z0 is re-encoded (the attack uses .mode(), so it is deterministic).

For every image it decodes, side by side:
    clean | D(z0) | D(z') | D(dz) | D(-dz) | |D(z') - D(z0)| x8
where dz = z' - z0, and prints the surrogate's prediction for each decoded image.
Output: outputs/<surrogate>/<run>/delta_decode/{panel.png, stats.json}.
"""

import argparse
import json
import logging
from pathlib import Path

import matplotlib
import numpy as np
import torch
from diffusers import AutoencoderKL
from diffusers.image_processor import VaeImageProcessor
from PIL import Image

import config as cfg
from vae.autoencoder import load_vae, encode as vae_encode, decode as vae_decode
from vae.generate_adversarial_image import generate_adversarial_image
from models import load_classifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logger = logging.getLogger("vae_experiment.delta")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="Run name under outputs/<surrogate>/ (settings come from its run.json).")
    p.add_argument("--surrogate", default="resnet50")
    p.add_argument("--n", type=int, default=6, help="Number of images (taken evenly from the run's image list).")
    p.add_argument("--images", nargs="+", help="Explicit image file names instead of --n.")
    p.add_argument("--data-dir", type=Path, default=cfg.IMAGENET_DIR)
    p.add_argument("--output-dir", type=Path, default=cfg.OUTPUT_DIR)
    p.add_argument("--device", default=cfg.DEVICE)
    return p.parse_args()


@torch.no_grad()
def decode(vae: AutoencoderKL, z: torch.Tensor) -> torch.Tensor:
    """Latent -> image in [0, 1], shape (1, 3, H, W)."""
    return (vae_decode(vae, z).float() / 2 + 0.5).clamp(0, 1)


@torch.no_grad()
def predict(model, preprocessing, image01: torch.Tensor) -> tuple[int, float]:
    probs = model(preprocessing(image01)).softmax(-1)[0]
    top = int(probs.argmax())
    return top, float(probs[top])


def to_numpy(image01: torch.Tensor) -> np.ndarray:
    return (image01[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    run_dir = args.output_dir / args.surrogate / args.run
    run = json.loads((run_dir / "run.json").read_text())
    settings = {k: v for k, v in run["settings"].items() if k != "lr_schedule"}
    settings["lr_schedule"] = run["settings"].get("lr_schedule", False)
    names = args.images or run["images"][:: max(1, len(run["images"]) // args.n)][: args.n]
    out_dir = run_dir / "delta_decode"
    out_dir.mkdir(exist_ok=True)

    vae = load_vae(args.device)
    model, preprocessing, weights = load_classifier(args.surrogate, args.device)
    model.eval()
    categories = __import__("torchvision").models.get_weight(weights).meta["categories"]
    processor = VaeImageProcessor(vae_scale_factor=8)

    captured: dict[str, torch.Tensor] = {}
    original_decode = vae.decode

    def capturing_decode(z, *a, **kw):
        captured["z"] = z.detach().float().clone()  # last call = final adversarial latent
        return original_decode(z, *a, **kw)

    rows, stats = [], []
    for name in names:
        label = int(Path(name).stem.rsplit("_label", 1)[1])
        image = Image.open(args.data_dir / name).convert("RGB")
        torch.manual_seed(run.get("seed", cfg.SEED))
        vae.decode = capturing_decode
        try:
            generate_adversarial_image(vae, model, image, label, **settings)
        finally:
            vae.decode = original_decode
        z_adv = captured["z"]
        x = processor.preprocess(image.resize((settings["width"], settings["height"]))).to(args.device, vae.dtype)
        with torch.no_grad():
            z_0 = vae_encode(vae, x)
        dz = z_adv - z_0

        clean = (x.float() / 2 + 0.5).clamp(0, 1)
        images = {
            "clean": clean, "D(z0)": decode(vae, z_0), "D(z')": decode(vae, z_adv),
            "D(dz)": decode(vae, dz), "D(-dz)": decode(vae, -dz),
        }
        preds = {k: predict(model, preprocessing, v) for k, v in images.items()}
        diff = (images["D(z')"] - images["D(z0)"]).abs() * 8
        stat = {
            "image": name, "label": label, "label_name": categories[label],
            "z0_std": float(z_0.std()), "z0_absmax": float(z_0.abs().max()),
            "dz_std": float(dz.std()), "dz_absmax": float(dz.abs().max()),
            "dz_l2_over_z0_l2": float(dz.norm() / z_0.norm()),
            "dz_z0_cosine": float(torch.nn.functional.cosine_similarity(dz.flatten(), z_0.flatten(), dim=0)),
            "predictions": {k: {"class": c, "name": categories[c], "prob": p} for k, (c, p) in preds.items()},
        }
        stats.append(stat)
        logger.info("%s | %s", name, " | ".join(f"{k}: {categories[c]} ({p:.2f})" for k, (c, p) in preds.items()))
        rows.append((images, preds, diff.clamp(0, 1), stat))

    columns = ["clean", "D(z0)", "D(z')", "D(dz)", "D(-dz)"]
    fig, axes = plt.subplots(len(rows), len(columns) + 1, figsize=(3.2 * (len(columns) + 1), 3.5 * len(rows)),
                             squeeze=False)
    for i, (images, preds, diff, stat) in enumerate(rows):
        for j, key in enumerate(columns):
            c, p = preds[key]
            axes[i][j].imshow(to_numpy(images[key]))
            axes[i][j].set_title(f"{key}\n{categories[c][:22]} ({p:.2f})", fontsize=9)
        axes[i][-1].imshow(to_numpy(diff))
        axes[i][-1].set_title(f"|D(z')-D(z0)| x8\n|dz|/|z0|={stat['dz_l2_over_z0_l2']:.2f}", fontsize=9)
        for ax in axes[i]:
            ax.axis("off")
    fig.suptitle(f"{args.run}: decoding the latent perturbation dz = z' - z0 on its own "
                 f"(titles: {args.surrogate} prediction)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(out_dir / "panel.png", dpi=90)
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    logger.info("Wrote %s and %s", out_dir / "panel.png", out_dir / "stats.json")


if __name__ == "__main__":
    main()
