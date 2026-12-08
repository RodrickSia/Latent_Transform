"""LTA latent attack on CLIP surrogates: zero-shot ImageNet classification and image-text retrieval.

    uv run python -m vlm.main --task zeroshot  --surrogate clip_b16 --run-name margin_k9999_none \
        --objective margin --kappa 9999 --penalty-norm none
    uv run python -m vlm.main --task retrieval --dataset flickr30k --surrogate clip_b32 --run-name ...

The surrogate is a CLIP image encoder with a fixed text head, so the unchanged attack
(vae.generate_adversarial_image, untargeted margin or CE) runs on it:
    zeroshot:  logits over the 1000 prompt-ensembled class embeddings; label = true class.
    retrieval: logits over every caption of the test set; the "true class" is the image's own
               5 captions (margin: best other caption - best own caption; CE: logsumexp form).
Outputs: outputs/vlm/<task>_<dataset>/<surrogate>/<run-name>/{images, run.json, run.log, results.json,
<target>_predictions.csv | <target>_retrieval.csv}. Scoring is vlm.evaluate.
"""

import argparse
import json
import logging
import time
from collections.abc import Sequence
from pathlib import Path

import torch
from PIL import Image
from tqdm.auto import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

import config as cfg
from vae.autoencoder import load_vae
from vae.generate_adversarial_image import AttackSettings, generate_adversarial_image
from vae.main import write_json
from vlm.data import load_eval_set
from vlm.evaluate import evaluate_run, print_table
from vlm.models import VLM_SURROGATES, VLM_TARGETS, RetrievalHead, ZeroShotHead, load_vlm
from vlm.text import caption_embeddings, zeroshot_weights

logger = logging.getLogger("vae_experiment")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=("zeroshot", "retrieval"), required=True)
    p.add_argument("--dataset", choices=("imagenet", "flickr30k", "flickr30k_full", "coco"),
                   help="Default: imagenet for zeroshot, flickr30k for retrieval.")
    p.add_argument("--surrogate", choices=VLM_SURROGATES, default="clip_b16")
    p.add_argument("--targets", nargs="+", default=["all"], help=f"'all' or any of: {' '.join(VLM_TARGETS)}")
    p.add_argument("--run-name", required=True)
    p.add_argument("--limit", type=int, help="First N images (retrieval: also only their captions).")
    p.add_argument("--output-dir", type=Path, default=cfg.OUTPUT_DIR)
    p.add_argument("--device", default=cfg.DEVICE)
    # attack settings: same meaning and defaults as vae.main
    p.add_argument("--objective", choices=("margin", "ce"), default=cfg.OBJECTIVE)
    p.add_argument("--kappa", type=float, default=cfg.KAPPA)
    p.add_argument("--penalty-norm", choices=("l2", "l1", "paper", "none"), default=cfg.PENALTY_NORM)
    p.add_argument("--penalty-weight", type=float, default=cfg.LAMBDA)
    p.add_argument("--steps", type=int, default=cfg.T)
    p.add_argument("--latent-mode", action="store_true")
    p.add_argument("--lr-schedule", action="store_true")
    p.add_argument("--linf-eps", type=float, help="In-loop L-inf budget, 0-255 scale (default: off).")
    p.add_argument("--bound", choices=("hard", "soft"), default="hard")
    p.add_argument("--ops-neighbors", type=int, default=0)
    p.add_argument("--ops-operators", type=int, default=0)
    p.add_argument("--ops-beta", type=float, default=2.0)
    p.add_argument("--ops-batch-size", type=int, default=32)
    p.add_argument("--early-stop-margin", type=float)
    p.add_argument("--resume", action="store_true", help="Reuse the run directory; skip images already saved.")
    p.add_argument("--skip-eval", action="store_true", help="Only generate (score later with vlm.evaluate).")
    args = p.parse_args(argv)
    args.dataset = args.dataset or ("imagenet" if args.task == "zeroshot" else "flickr30k")
    if (args.task == "zeroshot") != (args.dataset == "imagenet"):
        p.error("zeroshot uses --dataset imagenet; retrieval uses flickr30k, flickr30k_full or coco")
    if not args.run_name.strip() or "/" in args.run_name or args.run_name in {".", ".."}:
        p.error("--run-name must be a plain name")
    if args.limit is not None and args.limit <= 0:
        p.error("--limit must be positive")
    if args.kappa < 0 or args.steps <= 0 or args.penalty_weight < 0:
        p.error("--kappa and --penalty-weight must be >= 0, --steps > 0")
    if (args.ops_neighbors > 0) != (args.ops_operators > 0):
        p.error("--ops-neighbors and --ops-operators must both be positive or both 0")
    unknown = set(args.targets) - {"all", *VLM_TARGETS}
    if unknown:
        p.error(f"unknown targets: {', '.join(sorted(unknown))}")
    return args


def run_experiment(args: argparse.Namespace, run_dir: Path) -> None:
    started = time.perf_counter()
    eval_set = load_eval_set(args.dataset, args.limit)
    targets = list(VLM_TARGETS) if args.targets == ["all"] else args.targets
    surrogate = load_vlm(args.surrogate, args.device)
    settings: AttackSettings = {
        "steps": args.steps, "k": cfg.K, "epsilon": cfg.EPSILON, "penalty_weight": args.penalty_weight,
        "learning_rate": cfg.LR, "smoothing_interval": cfg.N, "kernel_size": cfg.SMOOTH_KERNEL_SIZE,
        "sigma": cfg.SMOOTH_SIGMA, "width": cfg.W, "height": cfg.H,
        # the surrogate's own input size and normalization (CLIP, not ImageNet statistics)
        "crop_size": surrogate.image_size, "mean": surrogate.mean, "std": surrogate.std,
        "objective": args.objective, "kappa": args.kappa, "penalty_norm": args.penalty_norm,
        "latent_mode": args.latent_mode, "lr_schedule": args.lr_schedule, "log_interval": cfg.LOG_INTERVAL,
        "linf_eps": None if args.linf_eps is None else args.linf_eps / 255,
        "ops_neighbors": args.ops_neighbors, "ops_operators": args.ops_operators,
        "ops_beta": args.ops_beta, "ops_batch_size": args.ops_batch_size,
        "early_stop_margin": args.early_stop_margin, "bound": args.bound,
    }
    if eval_set.task == "zeroshot":
        head = ZeroShotHead(surrogate, zeroshot_weights(surrogate))
    else:
        # margin compares the best own caption; CE uses the logsumexp over own captions
        head = RetrievalHead(surrogate, caption_embeddings(surrogate, eval_set.name, eval_set.captions),
                             reduce="max" if args.objective == "margin" else "logsumexp")
    head = head.to(args.device).eval().requires_grad_(False)

    manifest = {
        "status": "running", "task": eval_set.task, "dataset": eval_set.name, "limit": args.limit,
        "run_name": args.run_name, "surrogate": args.surrogate, "surrogate_weights": surrogate.weights,
        "targets": targets, "seed": cfg.SEED, "device": args.device, "vae": cfg.VAE_MODEL,
        "settings": settings, "images": [s.path.name for s in eval_set.samples],
        "attack": ("untargeted; logits = logit_scale * cos(image, text); zeroshot labels = ImageNet class, "
                   "retrieval label = the image's own captions (column 0 of RetrievalHead)"),
    }
    write_json(run_dir / "run.json", manifest)
    logger.info("Starting VLM attack | task=%s | dataset=%s | surrogate=%s | images=%d | targets=%s",
                eval_set.task, eval_set.name, args.surrogate, len(eval_set.samples), targets)
    logger.info("Attack settings | %s", settings)

    torch.manual_seed(cfg.SEED)
    image_dir = run_dir / "images"
    image_dir.mkdir(exist_ok=args.resume)
    vae = load_vae(args.device)
    progress = tqdm(eval_set.samples, desc=f"Generating ({args.surrogate})", unit="image", dynamic_ncols=True,
                    disable=None)
    for index, sample in enumerate(progress, 1):
        output_path = image_dir / f"{sample.path.stem}_adversarial.png"
        if args.resume and output_path.exists():
            continue
        if eval_set.task == "zeroshot":
            label = sample.label
        else:
            head.set_positives(sample.captions)
            label = 0
        logger.info("Generating image %d/%d | input=%s", index, len(eval_set.samples), sample.path.name)
        with Image.open(sample.path) as source:
            adversarial = generate_adversarial_image(vae, head, source, label, **settings)
        temp_path = output_path.with_name(output_path.name + ".tmp")
        adversarial.save(temp_path, format="PNG")
        temp_path.replace(output_path)
    del head, surrogate, vae
    if str(args.device).startswith("cuda"):
        torch.cuda.empty_cache()
    manifest["generation_seconds"] = time.perf_counter() - started
    write_json(run_dir / "run.json", manifest)

    if not args.skip_eval:
        results = evaluate_run(run_dir, eval_set, targets, args.device)
        print_table(results, eval_set.task)
    manifest["status"] = "completed" if not args.skip_eval else "generated"
    manifest["elapsed_seconds"] = time.perf_counter() - started
    write_json(run_dir / "run.json", manifest)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    run_dir = args.output_dir / "vlm" / f"{args.task}_{args.dataset}" / args.surrogate / args.run_name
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
        logger.exception("VLM attack failed | run=%s", run_dir)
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
