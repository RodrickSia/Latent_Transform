"""Agent driver for the LTA (latent transform attack) experiment.

Run from the repo root with:
    PYTHONPATH=src uv run python .claude/skills/run-latent-transform/driver.py <mode> [opts]

Modes:
    attack  Direct invocation of generate_adversarial_image on ONE image with the
            real SD-1.5 VAE + real surrogate. Prints surrogate clean/adv predictions,
            Linf/PSNR, and writes a clean|adv|10x-diff panel PNG. Use for PRs that
            touch src/vae/generate_adversarial_image.py, src/vae/loss.py, src/vae/utils.py.
    run     Full vae.main pipeline (generate -> save PNGs -> evaluate -> json/csv)
            on a few images with config overrides (fewer steps). Use for PRs that
            touch src/vae/main.py, src/models.py, run scripts, output format.

Config overrides (both modes): --steps (cfg.T), --k (cfg.K), --smooth-every (cfg.N).
Any other main.py flag can be passed after `--` in `run` mode.
"""

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

import config as cfg  # noqa: E402

DEFAULT_OUT = ROOT / "outputs" / "_driver"


def apply_overrides(args: argparse.Namespace) -> None:
    if args.steps is not None:
        cfg.T = args.steps
    if args.k is not None:
        cfg.K = args.k
    if args.smooth_every is not None:
        cfg.N = args.smooth_every


def pick_image(spec: str | None) -> Path:
    paths = sorted(cfg.IMAGENET_DIR.glob("*_label*.png"))
    if not paths:
        sys.exit(f"No images in {cfg.IMAGENET_DIR}; run src/download_imagenet_eval.py")
    if spec is None:
        return paths[0]
    path = Path(spec)
    if path.is_file():
        return path
    matches = [p for p in paths if p.name.startswith(spec)]
    if not matches:
        sys.exit(f"No image matching {spec!r} in {cfg.IMAGENET_DIR}")
    return matches[0]


def predict(model, preprocessing, image: Image.Image, device: str) -> tuple[int, float]:
    with torch.inference_mode():
        logits = model(preprocessing(image).unsqueeze(0).to(device))
        prob = logits.softmax(1)[0]
        top = int(prob.argmax())
        return top, float(prob[top])


def attack(args: argparse.Namespace) -> None:
    import logging

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(name)s | %(message)s")
    logging.getLogger("vae_experiment").setLevel(logging.INFO)
    from vae.autoencoder import load_vae

    from vae.generate_adversarial_image import generate_adversarial_image
    from models import load_classifier

    apply_overrides(args)
    path = pick_image(args.image)
    label = int(path.stem.rsplit("_label", 1)[1])
    torch.manual_seed(cfg.SEED)
    t0 = time.perf_counter()
    vae = load_vae(args.device)
    model, preprocessing, weights = load_classifier(args.surrogate, args.device)
    print(f"[driver] loaded VAE + {args.surrogate} ({weights}) in {time.perf_counter() - t0:.1f}s", flush=True)

    with Image.open(path) as source:
        clean = source.convert("RGB").resize((cfg.W, cfg.H))
    settings = dict(
        steps=cfg.T, k=cfg.K, epsilon=cfg.EPSILON, penalty_weight=cfg.LAMBDA,
        learning_rate=cfg.LR, smoothing_interval=cfg.N, kernel_size=cfg.SMOOTH_KERNEL_SIZE,
        sigma=cfg.SMOOTH_SIGMA, width=cfg.W, height=cfg.H, crop_size=cfg.CROP_SIZE,
        mean=cfg.IMAGENET_MEAN, std=cfg.IMAGENET_STD, objective=args.objective,
        kappa=args.kappa, penalty_norm=args.penalty_norm, latent_mode=args.latent_mode,
        lr_schedule=args.lr_schedule, log_interval=max(1, cfg.T // 5),
    )
    t0 = time.perf_counter()
    adversarial = generate_adversarial_image(vae, model, clean, label, **settings)
    attack_s = time.perf_counter() - t0

    clean_pred = predict(model, preprocessing, clean, args.device)
    adv_pred = predict(model, preprocessing, adversarial, args.device)
    a = np.asarray(clean, dtype=np.float32)
    b = np.asarray(adversarial, dtype=np.float32)
    diff = np.abs(a - b)
    mse = float((diff ** 2).mean())
    psnr = 10 * math.log10(255 ** 2 / mse) if mse else float("inf")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{path.stem}_{args.objective}_{args.penalty_norm}{'_latent' if args.latent_mode else ''}{'_sched' if args.lr_schedule else ''}_T{cfg.T}"
    panel = np.concatenate([a, b, np.clip(diff * 10, 0, 255)], axis=1).astype(np.uint8)
    panel_path = out_dir / f"{stem}_panel.png"
    Image.fromarray(panel).save(panel_path)
    adversarial.save(out_dir / f"{stem}_adversarial.png")

    print(f"[driver] image={path.name} label={label} steps={cfg.T} k={cfg.K} attack_time={attack_s:.1f}s")
    print(f"[driver] surrogate clean_pred={clean_pred[0]} (p={clean_pred[1]:.3f}) "
          f"adv_pred={adv_pred[0]} (p={adv_pred[1]:.3f}) fooled={adv_pred[0] != label}")
    print(f"[driver] linf_255={diff.max():.1f} l1_255={diff.mean():.2f} psnr_db={psnr:.2f}")
    print(f"[driver] panel (clean | adversarial | 10x diff) -> {panel_path}")


def run(args: argparse.Namespace, extra: list[str]) -> None:
    from vae import main

    apply_overrides(args)
    argv = [
        "--surrogate", args.surrogate, "--transfer-model", args.transfer_model,
        "--run-name", args.run_name, "--limit", str(args.limit),
        "--output-dir", str(args.out), "--device", args.device,
        "--objective", args.objective, "--kappa", str(args.kappa),
        "--penalty-norm", args.penalty_norm,
        *(["--latent-mode"] if args.latent_mode else []),
        *(["--lr-schedule"] if args.lr_schedule else []), *extra,
    ]
    print(f"[driver] cfg.T={cfg.T} cfg.K={cfg.K} cfg.N={cfg.N} main.py {' '.join(argv)}", flush=True)
    main.main(argv)
    run_dir = Path(args.out) / args.surrogate / args.run_name
    print(f"[driver] run dir -> {run_dir}")
    print((run_dir / "results.json").read_text())


def parse() -> tuple[argparse.Namespace, list[str]]:
    argv = sys.argv[1:]
    extra: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    for name in ("attack", "run"):
        p = sub.add_parser(name)
        p.add_argument("--surrogate", default="resnet50")
        p.add_argument("--device", default=cfg.DEVICE)
        p.add_argument("--objective", choices=("margin", "ce"), default=cfg.OBJECTIVE)
        p.add_argument("--kappa", type=float, default=cfg.KAPPA)
        p.add_argument("--penalty-norm", choices=("l2", "l1", "paper", "none"), default=cfg.PENALTY_NORM)
        p.add_argument("--latent-mode", action="store_true")
        p.add_argument("--lr-schedule", action="store_true", help="Adaptive gamma * lr schedule.")
        p.add_argument("--steps", type=int, help="Override cfg.T (default 150).")
        p.add_argument("--k", type=int, help="Override cfg.K (EOT samples, default 4).")
        p.add_argument("--smooth-every", type=int, help="Override cfg.N (default 10).")
        p.add_argument("--out", default=str(DEFAULT_OUT))
        if name == "attack":
            p.add_argument("--image", help="Path, or filename prefix in data/imagenet_eval (e.g. 00026).")
        else:
            p.add_argument("--transfer-model", default="resnet50", help="One target or 'all'.")
            p.add_argument("--limit", type=int, default=2)
            p.add_argument("--run-name", default=f"smoke_{time.strftime('%Y%m%d_%H%M%S')}")
    return parser.parse_args(argv), extra


if __name__ == "__main__":
    args, extra = parse()
    if args.mode == "attack":
        attack(args)
    else:
        run(args, extra)
