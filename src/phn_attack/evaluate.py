"""Turn a trained PHN into a front: one forward pass per (ray, image).

    PYTHONPATH=src python -m phn_attack.evaluate --run-name NAME --n-rays 7

For every ray it saves adversarial PNGs under ``rays/ray_<i>/images`` and
scores them with the same code as ``main.py`` (target ASR) and
``analyze_run.py`` (PSNR / L1 / L2 / Linf). Results go to ``front.json``.
"""

import argparse
import json
import logging
import shutil
from collections.abc import Sequence
from pathlib import Path

import torch
from diffusers.image_processor import VaeImageProcessor

import config as cfg
from vae.autoencoder import load_vae, encode as vae_encode, decode as vae_decode
from analyze_run import quality_metrics
from vae.main import evaluate_target, write_json
from models import TARGETS, load_classifier
from phn_attack.data import LabelledImages
from phn_attack.model import RayHypernet, apply_target
from phn_attack.rays import ray_grid

logger = logging.getLogger("vae_experiment")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-name", required=True)
    p.add_argument("--output-dir", type=Path, default=cfg.OUTPUT_DIR)
    p.add_argument("--data-dir", type=Path, default=cfg.IMAGENET_DIR)
    p.add_argument("--n-rays", type=int, default=7)
    p.add_argument("--min-weight", type=float, default=0.05)
    p.add_argument("--r-penalty", type=float, nargs="+",
                   help="Explicit r_penalty values (ray = (1 - r, r)); overrides --n-rays / --min-weight.")
    p.add_argument("--transfer-model", choices=(*TARGETS, "all"), default="all")
    p.add_argument("--limit", type=int, help="Evaluate only the first N images.")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", default=cfg.DEVICE)
    return p.parse_args(argv)


@torch.no_grad()
def generate(vae, hnet, dataset: LabelledImages, ray: tuple[float, float], out_dir: Path,
             batch_size: int, device: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    processor = VaeImageProcessor(vae_scale_factor=8)
    weights = hnet(torch.tensor(ray, dtype=torch.float32, device=device))  # hnet.max_delta comes from the checkpoint
    for start in range(0, len(dataset), batch_size):
        indices = range(start, min(start + batch_size, len(dataset)))
        x = torch.stack([dataset[i][0] for i in indices]).to(device)
        z_0 = vae_encode(vae, x)
        decoded = vae_decode(vae, apply_target(z_0, weights, hnet.max_delta))
        if not torch.isfinite(decoded).all().item():
            raise FloatingPointError(f"Non-finite decoded image for ray {ray}.")
        images = processor.postprocess(decoded.float(), output_type="pil")
        for i, image in zip(indices, images):
            image.save(out_dir / f"{dataset.paths[i].stem}_adversarial.png", format="PNG")


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    run_dir = args.output_dir / "phn" / args.run_name
    manifest = json.loads((run_dir / "phn_run.json").read_text())
    if manifest.get("status") != "completed":
        raise RuntimeError(f"PHN run is {manifest.get('status')!r}, not completed: {run_dir}")
    surrogate = manifest["args"]["surrogate"]
    checkpoint = torch.load(run_dir / "hnet.pt", map_location=args.device)
    hnet = RayHypernet(**checkpoint["config"]).to(args.device).eval()
    hnet.load_state_dict(checkpoint["state_dict"])

    dataset = LabelledImages(args.data_dir, (cfg.W, cfg.H), args.limit)
    samples = list(zip(dataset.paths, dataset.labels))
    targets = list(TARGETS) if args.transfer_model == "all" else [args.transfer_model]
    if args.r_penalty:
        if not all(0 < r < 1 for r in args.r_penalty):
            raise ValueError("--r-penalty values must be in (0, 1).")
        rays = [(1 - r, r) for r in sorted(args.r_penalty)]
    else:
        rays = ray_grid(args.n_rays, args.min_weight)
    stale = run_dir / "rays"
    for old in sorted(stale.glob("ray_*"))[len(rays):] if stale.is_dir() else []:
        shutil.rmtree(old)
    ray_dirs = [run_dir / "rays" / f"ray_{i:02d}" for i in range(len(rays))]

    vae = load_vae(args.device)
    for ray, ray_dir in zip(rays, ray_dirs):
        logger.info("Generating | ray=(%.3f, %.3f) | images=%d", *ray, len(dataset))
        generate(vae, hnet, dataset, ray, ray_dir / "images", args.batch_size, args.device)
    del vae, hnet
    if str(args.device).startswith("cuda"):
        torch.cuda.empty_cache()

    results: list[dict] = [{} for _ in rays]
    for name in targets:  # one classifier in memory at a time, scored on every ray
        model, preprocessing, weights = load_classifier(name, args.device)
        for i, ray_dir in enumerate(ray_dirs):
            metrics = evaluate_target(
                model, preprocessing, samples, ray_dir / "images",
                ray_dir / f"{name}_predictions.csv", args.device,
            )
            results[i][name] = {"weights": weights, **metrics}
        del model
        if str(args.device).startswith("cuda"):
            torch.cuda.empty_cache()

    front = []
    for ray, ray_dir, result in zip(rays, ray_dirs, results):
        write_json(ray_dir / "results.json", result)
        quality = quality_metrics(ray_dir, args.data_dir, (cfg.W, cfg.H))
        write_json(ray_dir / "quality.json", quality)
        transfer = [result[t]["asr_pct"] for t in targets if t != surrogate]
        front.append({
            "ray_attack": ray[0], "ray_penalty": ray[1], "run_dir": str(ray_dir),
            "psnr_db": quality["psnr_db"], "l1_mean_abs_error_255": quality["l1_mean_abs_error_255"],
            "l2_rmse_255": quality["l2_rmse_255"], "linf_255": quality["linf_255"],
            "asr_pct": {t: result[t]["asr_pct"] for t in targets},
            "mean_transfer_asr_pct": sum(transfer) / len(transfer) if transfer else None,
        })
    write_json(run_dir / "front.json", {"solver": manifest["args"]["solver"], "surrogate": surrogate, "front": front})

    print(f"\nPHN-{manifest['args']['solver'].upper()} front ({run_dir.name}, {len(dataset)} images)")
    print(f"{'r_attack':>8} {'r_pen':>6} {'PSNR':>7} {'L2/255':>7} {'whitebox':>9} {'transfer':>9}")
    for row in front:
        wb = row["asr_pct"].get(surrogate)
        tr = row["mean_transfer_asr_pct"]
        print(f"{row['ray_attack']:8.2f} {row['ray_penalty']:6.2f} {row['psnr_db']:7.2f} "
              f"{row['l2_rmse_255']:7.2f} {('-' if wb is None else f'{wb:.1f}'):>9} {('-' if tr is None else f'{tr:.1f}'):>9}")


if __name__ == "__main__":
    main()
