# This script is to implemenet the faithful ness of the linf pixel map for the explainability of the model
#
#     uv run python -m explainability.eval --limit 100
#
# The pixel diff |adversarial - clean| ranks the pixels of the CLEAN image by importance.
# Deletion: start from the clean image and turn the most important pixels black, step by step.
# Insertion: start from a black image and put the most important clean pixels back, step by step.
# After every step the classifier (--model, default resnet50) scores the image; we track the softmax probability of the class it
# predicts on the clean image. Deletion AUC: lower is better. Insertion AUC: higher is better.
# A random pixel order is run on the same images as the reference.

import argparse
import csv
from pathlib import Path

import math

import numpy as np
import torch
from torchvision.transforms.functional import gaussian_blur
from PIL import Image

import config as cfg
from models import load_classifier


RUN_DIR = cfg.OUTPUT_DIR / "resnet50" / "resnet50_margin_kappa9999_none_pixel"


def load_scorer(name: str, device: str):
    """(model, preprocessing) for the classifier scored on every step.

    torchvision/timm classifiers come from models.load_classifier. CLIP-style models (vlm.models names such as
    clip_b16) are scored as zero-shot ImageNet classifiers: logits over the prompt-ensembled class embeddings,
    the same head the zero-shot attack and evaluation use."""
    from vlm.models import VLM_MODELS
    if name in VLM_MODELS:
        from vlm.models import ZeroShotHead, load_vlm
        from vlm.text import zeroshot_weights
        vlm = load_vlm(name, device)
        head = ZeroShotHead(vlm, zeroshot_weights(vlm)).to(device).eval().requires_grad_(False)
        return head, vlm.preprocessing
    model, preprocessing, _ = load_classifier(name, device)
    return model, preprocessing
OUT_DIR = Path(__file__).resolve().parent / "results"


# Load the best sample which is the resnet/kappa999_margin no penalty
def load_samples(run_dir: Path = RUN_DIR, data_dir: Path = cfg.IMAGENET_DIR) -> list[list[Path]]:
    # every adversarial image is saved as <clean stem>_adversarial.png in run_dir/images
    samples = []
    for adversarial in sorted((run_dir / "images").glob("*_adversarial.png")):
        clean = data_dir / f"{adversarial.stem.removesuffix('_adversarial')}.png"
        if not clean.is_file():
            raise FileNotFoundError(f"Missing clean image {clean} for {adversarial.name}")
        samples.append([clean, adversarial])
    if not samples:
        raise FileNotFoundError(f"No adversarial images under {run_dir / 'images'}")
    return samples


def load_rgb(path: Path, size: tuple[int, int] | None = None) -> torch.Tensor:
    # PIL resize is exactly what the attack and evaluation pipeline used
    image = Image.open(path).convert("RGB")
    if size is not None:
        image = image.resize(size)
    array = np.asarray(image, dtype=np.float32) / 255
    # (3, H, W) in [0, 1]
    return torch.from_numpy(array).permute(2, 0, 1)


def save_rgb(image: torch.Tensor, path: Path) -> None:
    array = (image.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
    Image.fromarray(array).save(path)


def importance_order(clean: torch.Tensor, adversarial: torch.Tensor, sigma: float = 0.0) -> torch.Tensor:
    # one importance value per pixel: how much the attack changed it, summed over R, G, B
    importance = (adversarial - clean).abs().sum(dim=0)
    if sigma > 0:
        # Gaussian smoothing of the map: neighbouring changes add up, isolated pixels and ties fade
        size = 2 * math.ceil(3 * sigma) + 1
        importance = gaussian_blur(importance[None, None], kernel_size=[size, size], sigma=[sigma, sigma])[0, 0]
    importance = importance.flatten()
    # pixel indices from the most changed to the least changed
    return torch.argsort(importance, descending=True)


def curve_images(clean: torch.Tensor, order: torch.Tensor, ks: torch.Tensor, mode: str) -> torch.Tensor:
    # rank[p] = position of pixel p in the importance order (0 = most important)
    num_pixels = order.numel()
    rank = torch.empty(num_pixels, dtype=torch.long, device=order.device)
    rank[order] = torch.arange(num_pixels, device=order.device)
    # one mask per step: True for the k most important pixels
    top = (rank[None, :] < ks[:, None]).view(len(ks), 1, *clean.shape[1:])
    black = torch.zeros_like(clean)
    if mode == "deletion":
        # top-k pixels of the clean image become black
        return torch.where(top, black, clean)
    # insertion: black image with the top-k clean pixels put back
    return torch.where(top, clean, black)


@torch.inference_mode()
def curve(model, preprocessing, clean, order, target, step, mode, batch_size):
    num_pixels = order.numel()
    # number of pixels changed at each step: 0, step, 2*step, ..., all
    ks = torch.arange(0, num_pixels + step, step, device=order.device).clamp(max=num_pixels)
    scores = []
    for start in range(0, len(ks), batch_size):
        images = curve_images(clean, order, ks[start:start + batch_size], mode)
        probs = model(preprocessing(images)).softmax(dim=1)
        scores.append(probs[:, target])
    return torch.cat(scores).cpu()


def auc(scores: torch.Tensor) -> float:
    # trapezoid area under the curve, x axis normalized to [0, 1]
    return float((scores.sum() - scores[0] / 2 - scores[-1] / 2) / (len(scores) - 1))


def save(out_dir: Path, rows: list[dict], curves: dict[str, list]) -> None:
    with (out_dir / "auc.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez(out_dir / "curves.npz", **{key: np.stack(value) for key, value in curves.items()})


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=Path, default=RUN_DIR)
    p.add_argument("--model", default="resnet50", help="Classifier scored on every step (the run's surrogate); "
                   "a vlm.models name (e.g. clip_b16) scores it as a zero-shot ImageNet classifier.")
    p.add_argument("--limit", type=int, default=100, help="Number of images (0 = all).")
    p.add_argument("--step", type=int, default=256, help="Pixels changed per step (256 -> 257 points).")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=0, help="Seed of the random-order baseline.")
    p.add_argument("--smooth-sigma", type=float, default=0.0,
                   help="Gaussian sigma (pixels) applied to the diff map before ranking; 0 = raw map. "
                   "Results go to results/<run>_smooth<sigma>.")
    p.add_argument("--device", default=cfg.DEVICE)
    args = p.parse_args()

    # VLM run directories are named without the surrogate (outputs/vlm/<task>/<surrogate>/<run>), so prefix it
    run_name = args.run_dir.name if args.run_dir.name.startswith(args.model) else f"{args.model}_{args.run_dir.name}"
    out_dir = OUT_DIR / (run_name + (f"_smooth{args.smooth_sigma:g}" if args.smooth_sigma > 0 else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    model, preprocessing = load_scorer(args.model, args.device)
    samples = load_samples(args.run_dir)
    if args.limit:
        samples = samples[:args.limit]

    rows = []
    curves = {key: [] for key in ("deletion_map", "insertion_map", "deletion_random", "insertion_random")}
    for i, (clean_path, adversarial_path) in enumerate(samples):
        clean = load_rgb(clean_path, (cfg.W, cfg.H)).to(args.device)
        adversarial = load_rgb(adversarial_path).to(args.device)
        label = int(clean_path.stem.rsplit("_label", 1)[1])

        # class the model predicts on the clean image; this probability is tracked on every step
        with torch.inference_mode():
            target = int(model(preprocessing(clean[None])).argmax())

        orders = {
            "map": importance_order(clean, adversarial, args.smooth_sigma),
            "random": torch.randperm(clean.shape[1] * clean.shape[2], device=args.device),
        }
        row = {"image": clean_path.name, "label": label, "clean_prediction": target}
        for name, order in orders.items():
            for mode in ("deletion", "insertion"):
                scores = curve(model, preprocessing, clean, order, target, args.step, mode, args.batch_size)
                curves[f"{mode}_{name}"].append(scores.numpy())
                row[f"{mode}_{name}"] = auc(scores)
        rows.append(row)

        # a few frames of the first image, to see what the model is shown
        if i == 0:
            ks = torch.tensor([int(f * clean[0].numel()) for f in (0.0, 0.05, 0.1, 0.2, 0.5)], device=args.device)
            for mode in ("deletion", "insertion"):
                for k, image in zip(ks.tolist(), curve_images(clean, orders["map"], ks, mode)):
                    save_rgb(image, out_dir / f"{clean_path.stem}_{mode}_{k}px.png")

        print(f"{i + 1}/{len(samples)} {clean_path.name}  "
              f"del map {row['deletion_map']:.3f} rand {row['deletion_random']:.3f} | "
              f"ins map {row['insertion_map']:.3f} rand {row['insertion_random']:.3f}", flush=True)
        # partial results survive a killed run
        if (i + 1) % 50 == 0:
            save(out_dir, rows, curves)

    save(out_dir, rows, curves)

    print(f"\n{len(rows)} images, run {args.run_dir.name}")
    print(f"{'order':<8} {'deletion AUC (lower better)':>28} {'insertion AUC (higher better)':>30}")
    for name in ("map", "random"):
        deletion = np.mean([r[f"deletion_{name}"] for r in rows])
        insertion = np.mean([r[f"insertion_{name}"] for r in rows])
        print(f"{name:<8} {deletion:>28.4f} {insertion:>30.4f}")
    print(f"results -> {out_dir}")


if __name__ == "__main__":
    main()
