"""Train a Pareto hypernetwork for the latent attack.

    PYTHONPATH=src python -m phn_attack.train --solver ls|epo --run-name NAME --train-dir DIR

``--solver ls`` is PHN-LS (fixed weighted sum), ``--solver epo`` is PHN-EPO.
Both go through the same ``solver(losses, ray, parameters)`` call from the
``phn`` package. The decoded latent smoothing of the per-image attack is not
used here: one forward pass replaces the optimization loop.
"""

import argparse
import csv
import itertools
import json
import logging
import time
from collections.abc import Sequence
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

import config as cfg
from vae.autoencoder import load_vae, encode as vae_encode, decode as vae_decode
from models import SURROGATES, load_classifier
from phn_attack.objectives import ObjectiveSettings, objective_vector
from phn_attack.data import LabelledImages
from phn_attack.model import RayHypernet, apply_target, count_parameters
from phn_attack.rays import sample_ray

logger = logging.getLogger("vae_experiment.phn")
EPO_FLOOR = 1e-6  # EPO takes log(r * loss): keep losses strictly positive


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--solver", choices=("ls", "epo"), required=True)
    p.add_argument("--run-name", required=True)
    p.add_argument("--surrogate", choices=SURROGATES, default="resnet50")
    p.add_argument("--train-dir", type=Path, default=cfg.TRAIN_DIR,
                   help="*_label*.png training images; must not overlap --data-dir.")
    p.add_argument("--data-dir", type=Path, default=cfg.IMAGENET_DIR,
                   help="Evaluation images, used only for the overlap check.")
    p.add_argument("--allow-eval-overlap", action="store_true",
                   help="Pipeline smoke tests only: allow training on evaluation images.")
    p.add_argument("--limit", type=int, help="Use only the first N training images.")
    p.add_argument("--output-dir", type=Path, default=cfg.OUTPUT_DIR)
    p.add_argument("--device", default=cfg.DEVICE)
    p.add_argument("--iterations", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--alpha", type=float, default=0.2, help="Dirichlet concentration for ray sampling.")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--latent-channels", type=int, default=4)
    p.add_argument("--channels", type=int, default=16, help="Width of the generated conv net.")
    p.add_argument("--hidden", type=int, default=64, help="Hypernetwork hidden size.")
    p.add_argument("--max-delta", type=float, default=0.0,
                   help="Bound on |z_adv - z0| through a scaled tanh; 0 (default) disables it. "
                   "Off by default: with max_delta=20 the tanh saturated (gradient 0) and the "
                   "hypernetwork collapsed to the same output for every ray. Needed for the L1 "
                   "penalty: its weak, constant gradient lets attack-heavy rays drift to |z| of "
                   "thousands, where the fp16 VAE decoder returns NaN. 500 stays near-linear "
                   "over the useful range (clean |z| < ~30) and far below the ~4000 NaN point.")
    p.add_argument("--max-skips", type=int, default=20,
                   help="Abort after this many consecutive skipped (non-finite) steps.")
    p.add_argument("--objective", choices=("margin", "ce"), default=cfg.OBJECTIVE)
    p.add_argument("--kappa", type=float, default=cfg.KAPPA)
    p.add_argument("--k", type=int, default=cfg.K, help="EOT samples per loss.")
    p.add_argument("--penalty-norm", choices=("l1", "l2", "paper"), default="l2")
    p.add_argument("--penalty-scale", type=float, default=1.0,
                   help="Multiplier on the penalty task to match its scale to the attack task.")
    p.add_argument("--latent-mode", action="store_true",
                   help="Penalty between z_adv and z0 instead of between images.")
    args = p.parse_args(argv)
    if min(args.iterations, args.batch_size, args.log_interval, args.k) <= 0:
        p.error("--iterations, --batch-size, --log-interval and --k must be positive")
    if args.kappa < 0 or args.penalty_scale <= 0 or args.alpha <= 0:
        p.error("--kappa must be >= 0; --penalty-scale and --alpha must be > 0")
    if args.max_delta < 0 or args.max_skips <= 0:
        p.error("--max-delta must be >= 0 (0 = unbounded) and --max-skips must be positive")
    if "/" in args.run_name or not args.run_name.strip() or args.run_name in {".", ".."}:
        p.error("--run-name must be a non-empty name without path separators")
    return args


def make_solver(name: str, hnet: torch.nn.Module):
    from phn.solvers import EPOSolver, LinearScalarizationSolver  # cvxpy is only needed for EPO

    if name == "ls":
        return LinearScalarizationSolver(n_tasks=2)
    return EPOSolver(n_tasks=2, n_params=count_parameters(hnet))


def write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False, default=str) + "\n", encoding="utf-8")


def infinite(loader: DataLoader):
    while True:
        yield from loader


def run(args: argparse.Namespace, run_dir: Path) -> None:
    started = time.perf_counter()
    torch.manual_seed(cfg.SEED)
    device = args.device
    dataset = LabelledImages(args.train_dir, (cfg.W, cfg.H), args.limit)
    if not args.allow_eval_overlap and args.data_dir.is_dir():
        overlap = {p.name for p in dataset.paths} & {p.name for p in args.data_dir.glob("*_label*.png")}
        if overlap:
            raise ValueError(
                f"{len(overlap)} training images are also evaluation images (e.g. {sorted(overlap)[0]}). "
                "Use a disjoint --train-dir, or --allow-eval-overlap for a smoke test."
            )
    manifest = {"status": "running", "kind": "phn", "args": vars(args), "images": len(dataset)}
    write_json(run_dir / "phn_run.json", manifest)

    vae = load_vae(device)
    surrogate, _, weights_name = load_classifier(args.surrogate, device)
    surrogate.eval().requires_grad_(False)
    manifest["surrogate_weights"] = weights_name

    hnet = RayHypernet(
        args.latent_channels, args.channels, args.hidden, args.max_delta or None,
    ).to(device)
    solver = make_solver(args.solver, hnet)
    optimizer = torch.optim.Adam(hnet.parameters(), lr=args.lr)
    settings = ObjectiveSettings(
        k=args.k, objective=args.objective, kappa=args.kappa,
        penalty_norm=args.penalty_norm, latent_mode=args.latent_mode,
        penalty_scale=args.penalty_scale,
    )
    logger.info(
        "Training PHN-%s | hypernet params=%d | images=%d | iterations=%d | batch=%d | %s",
        args.solver.upper(), count_parameters(hnet), len(dataset), args.iterations,
        args.batch_size, settings,
    )
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True,
        drop_last=len(dataset) >= args.batch_size, num_workers=args.workers,
    )
    batches = infinite(loader)
    skipped = consecutive = 0

    def skip(step: int, reason: str) -> None:
        nonlocal skipped, consecutive
        skipped += 1
        consecutive += 1
        logger.warning("Skipping step %d: %s (%d skipped, %d in a row)", step, reason, skipped, consecutive)
        if consecutive >= args.max_skips:
            raise FloatingPointError(f"{consecutive} consecutive non-finite steps; last: {reason}")

    with (run_dir / "train_log.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("step", "ray_attack", "ray_penalty", "attack_loss", "penalty_loss", "weighted_loss"))
        progress = tqdm(range(1, args.iterations + 1), desc=f"PHN-{args.solver}", unit="step",
                        dynamic_ncols=True, disable=None)
        for step in progress:
            x, labels = next(batches)
            x, labels = x.to(device), labels.to(device)
            with torch.no_grad():
                z_0 = vae_encode(vae, x)
            ray = sample_ray(args.alpha, device)
            z_adv = apply_target(z_0, hnet(ray), hnet.max_delta)
            decoded = vae_decode(vae, z_adv)
            adversarial = decoded.float() / 2 + 0.5
            original = (x.float() / 2 + 0.5).clamp(0, 1)
            losses = objective_vector(adversarial, original, z_adv, z_0, labels, surrogate, settings)
            if not torch.isfinite(losses).all().item():
                skip(step, f"non-finite losses {losses.tolist()} | max|z_adv|={z_adv.detach().abs().max():.1f}")
                continue
            solver_losses = losses.clamp_min(EPO_FLOOR) if args.solver == "epo" else losses
            weighted = solver(solver_losses, ray, list(hnet.parameters()))
            optimizer.zero_grad()
            weighted.backward()
            if not all(torch.isfinite(p.grad).all().item() for p in hnet.parameters() if p.grad is not None):
                skip(step, "non-finite gradient")
                continue
            optimizer.step()
            consecutive = 0
            if step == 1 or step % args.log_interval == 0 or step == args.iterations:
                row = (step, *ray.tolist(), *losses.tolist(), float(weighted))
                writer.writerow(row)
                handle.flush()
                progress.set_postfix(attack=f"{row[3]:.3f}", pen=f"{row[4]:.3f}", r_pen=f"{row[2]:.2f}")
                logger.info(
                    "Step %d/%d | ray=(%.3f, %.3f) | attack=%.5f | penalty=%.5f | weighted=%.5f | max|z_adv|=%.1f",
                    step, args.iterations, row[1], row[2], row[3], row[4], row[5],
                    z_adv.detach().abs().max().item(),
                )

    checkpoint = run_dir / "hnet.pt"
    temp = checkpoint.with_name(checkpoint.name + ".tmp")
    torch.save({
        "state_dict": hnet.state_dict(),
        "config": {
            "latent_channels": args.latent_channels, "channels": args.channels,
            "hidden": args.hidden, "max_delta": hnet.max_delta,
        },
    }, temp)
    temp.replace(checkpoint)
    manifest.update(status="completed", skipped_steps=skipped,
                    elapsed_seconds=time.perf_counter() - started)
    write_json(run_dir / "phn_run.json", manifest)
    logger.info("Training completed | elapsed=%.1fs | checkpoint=%s", manifest["elapsed_seconds"], checkpoint)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    run_dir = args.output_dir / "phn" / args.run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    handlers = [logging.StreamHandler(), logging.FileHandler(run_dir / "train.log", encoding="utf-8")]
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in handlers:
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    try:
        with logging_redirect_tqdm(loggers=[logger]):
            run(args, run_dir)
    except (Exception, KeyboardInterrupt):
        logger.exception("Training failed | run=%s", run_dir)
        path = run_dir / "phn_run.json"
        if path.exists():
            manifest = json.loads(path.read_text())
            manifest["status"] = "failed"
            write_json(path, manifest)
        raise
    finally:
        for handler in handlers:
            logger.removeHandler(handler)
            handler.close()


if __name__ == "__main__":
    main()
