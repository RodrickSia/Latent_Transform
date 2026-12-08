"""Re-evaluate saved LTA runs with the pixel perturbation clipped to an L-inf budget.

    uv run python -m vae.eps_clip_eval --eps 4 8 16

For every run under outputs/<surrogate>/ and every eps (on the 0-255 scale):

    delta   = adversarial_png - clean_image
    delta   = clip(delta, -eps, eps)
    clipped = clip(clean_image + delta, 0, 255)

The clipped PNGs go to <run>/eps_clip/eps<N>/images and are scored on every
target with main.evaluate_target, the same code main.py uses. A summary of all
runs is written to outputs/<surrogate>/eps_clip_summary.json.
"""

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import config as cfg
from analyze_run import quality_metrics
from batch_eval import clean_predictions, evaluate_target
from vae.main import write_json
from models import TARGETS, load_classifier

logger = logging.getLogger("vae_experiment")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--surrogate", default="resnet50")
    p.add_argument("--runs", nargs="+", help="Run names under outputs/<surrogate>/ (default: all).")
    p.add_argument("--eps", nargs="+", type=int, default=[4, 8, 16], help="L-inf budgets on the 0-255 scale.")
    p.add_argument("--transfer-model", choices=(*TARGETS, "all"), default="all")
    p.add_argument("--output-dir", type=Path, default=cfg.OUTPUT_DIR)
    p.add_argument("--data-dir", type=Path, default=cfg.IMAGENET_DIR)
    p.add_argument("--device", default=cfg.DEVICE)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=8)
    return p.parse_args(argv)


def clip_run(run_dir: Path, data_dir: Path, eps: int, out_dir: Path) -> list[tuple[Path, int]]:
    """Write the eps-clipped copy of every adversarial PNG; return (clean path, label) samples."""
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = []
    for adv_path in sorted((run_dir / "images").glob("*_adversarial.png")):
        stem = adv_path.stem.removesuffix("_adversarial")
        clean_path = data_dir / f"{stem}.png"
        samples.append((clean_path, int(stem.rsplit("_label", 1)[1])))
        if (out_dir / adv_path.name).is_file():
            continue
        with Image.open(clean_path) as handle:
            clean = np.asarray(handle.convert("RGB").resize((cfg.W, cfg.H)), dtype=np.int16)
        with Image.open(adv_path) as handle:
            adversarial = np.asarray(handle.convert("RGB"), dtype=np.int16)
        delta = np.clip(adversarial - clean, -eps, eps)
        clipped = np.clip(clean + delta, 0, 255).astype(np.uint8)
        Image.fromarray(clipped).save(out_dir / adv_path.name, format="PNG")
    return samples


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    root = args.output_dir / args.surrogate
    names = args.runs or sorted(p.parent.name for p in root.glob("*/run.json") if (p.parent / "images").is_dir())
    targets = list(TARGETS) if args.transfer_model == "all" else [args.transfer_model]

    jobs = []
    for name in names:
        for eps in args.eps:
            eps_dir = root / name / "eps_clip" / f"eps{eps}"
            logger.info("Clipping | run=%s | eps=%d/255", name, eps)
            jobs.append((name, eps, eps_dir, clip_run(root / name, args.data_dir, eps, eps_dir / "images")))

    results: dict[tuple[str, int], dict] = {(name, eps): {} for name, eps, _, _ in jobs}
    for target in targets:
        model, preprocessing, weights = load_classifier(target, args.device)
        loader = {"batch_size": args.batch_size, "workers": args.workers}
        clean_cache: dict[tuple, list[int]] = {}
        for name, eps, eps_dir, samples in jobs:
            key = tuple(path.name for path, _ in samples)
            if key not in clean_cache:
                clean_cache[key] = clean_predictions(model, preprocessing, samples, args.device, **loader)
            metrics = evaluate_target(model, preprocessing, samples, eps_dir / "images",
                                      eps_dir / f"{target}_predictions.csv", args.device,
                                      clean_cache[key], **loader)
            results[name, eps][target] = {"weights": weights, **metrics}
        del model
        if str(args.device).startswith("cuda"):
            torch.cuda.empty_cache()

    summary = []
    for name, eps, eps_dir, _ in jobs:
        result = results[name, eps]
        quality = quality_metrics(eps_dir, args.data_dir, (cfg.W, cfg.H))
        write_json(eps_dir / "results.json", result)
        write_json(eps_dir / "quality.json", quality)
        transfer = [result[t]["asr_pct"] for t in targets if t != args.surrogate]
        summary.append({
            "run": name, "eps_255": eps, "psnr_db": quality["psnr_db"], "linf_255": quality["linf"] * 255,
            "asr_pct": {t: result[t]["asr_pct"] for t in targets},
            "mean_transfer_asr_pct": sum(transfer) / len(transfer) if transfer else None,
        })
    summary_path = root / "eps_clip_summary.json"
    if summary_path.is_file() and args.runs:
        kept = [row for row in json.loads(summary_path.read_text())
                if (row["run"], row["eps_255"]) not in results]
        summary = kept + summary
    summary.sort(key=lambda row: (row["run"], row["eps_255"]))
    write_json(summary_path, summary)

    print(f"\nEps-clipped ASR (surrogate {args.surrogate}) -> {summary_path}")
    print(f"{'run':<42} {'eps':>4} {'PSNR':>6} {'whitebox':>9} {'transfer':>9}")
    for row in summary:
        wb = row["asr_pct"].get(args.surrogate)
        tr = row["mean_transfer_asr_pct"]
        print(f"{row['run']:<42} {row['eps_255']:>4} {row['psnr_db']:6.2f} "
              f"{('-' if wb is None else f'{wb:.1f}'):>9} {('-' if tr is None else f'{tr:.1f}'):>9}")


if __name__ == "__main__":
    main()
