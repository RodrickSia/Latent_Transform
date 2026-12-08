"""Diagnostics PDF for a PHN run: training losses and conv activation maps per ray.

    PYTHONPATH=src python -m phn_attack.diagnostics --run-name phn_ls_l2_pixel_1k

Pages:
    1. Training losses (attack, penalty, weighted) from train_log.csv, each point
       coloured by the ray sampled at that step, with a rolling median.
    2. Mean activation magnitude of each conv layer as a function of the ray. Flat
       lines mean the hypernetwork ignores the ray.
    3+. One page per sample image: the output of every ray, then the activation map
       (mean |activation| over channels, 32x32) of conv 1, conv 2 and conv 3 (delta).
       The conv net has no attention; these maps show where each layer responds.
Written to outputs/phn/<run>/diagnostics.pdf.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import ListedColormap
from PIL import Image
from torch.nn import functional as F

import config as cfg
from vae.autoencoder import load_vae, encode as vae_encode
from phn_attack.data import LabelledImages
from phn_attack.model import RayHypernet
from phn_attack.plot_front import INK, INK_2, SERIES, SURFACE, load_front, sparse, style

# Sequential, single hue (light -> dark blue), trimmed so the lightest step stays visible.
SEQ = ListedColormap(plt.cm.Blues(np.linspace(0.3, 1.0, 256)))
LAYERS = ["conv 1  |h₁|", "conv 2  |h₂|", "conv 3  |δ|"]


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-name", required=True)
    p.add_argument("--output-dir", type=Path, default=cfg.OUTPUT_DIR)
    p.add_argument("--data-dir", type=Path, default=cfg.IMAGENET_DIR)
    p.add_argument("--samples", type=int, default=3)
    p.add_argument("--rays", type=int, default=7, help="Evenly spaced rays shown (0 = all).")
    p.add_argument("--device", default=cfg.DEVICE)
    return p.parse_args(argv)


def read_log(run_dir: Path) -> dict[str, np.ndarray]:
    with (run_dir / "train_log.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return {key: np.array([float(r[key]) for r in rows]) for key in rows[0]}


def rolling_median(values: np.ndarray, window: int) -> np.ndarray:
    half = window // 2
    return np.array([np.median(values[max(0, i - half): i + half + 1]) for i in range(len(values))])


def loss_page(pdf, run: str, manifest: dict, log: dict) -> None:
    args = manifest["args"]
    panels = [
        ("attack_loss", "attack loss", "small = surrogate fooled"),
        ("penalty_loss", f"penalty loss ({args['penalty_norm']} × {args['penalty_scale']:g})",
         "small = image barely changed"),
        ("weighted_loss", "weighted loss (what the solver minimizes)", ""),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.6), facecolor=SURFACE, constrained_layout=True)
    window = max(5, len(log["step"]) // 20)
    for ax, (key, title, note) in zip(axes, panels):
        style(ax, "training step", title)
        points = ax.scatter(log["step"], log[key], c=log["ray_penalty"], cmap=SEQ, vmin=0, vmax=1,
                            s=16, linewidths=0, zorder=2)
        ax.plot(log["step"], rolling_median(log[key], window), color=INK, linewidth=1.6,
                label=f"rolling median ({window} logged steps)", zorder=3)
        ax.set_title(note, loc="left", fontsize=9, color=INK_2)
        ax.legend(loc="upper right", frameon=False, fontsize=8, labelcolor=INK_2)
    bar = fig.colorbar(points, ax=axes, fraction=0.02, pad=0.01)
    bar.set_label("r_penalty of the ray sampled at that step", color=INK_2)
    bar.ax.tick_params(colors=INK_2, labelsize=8)
    fig.suptitle(f"Training losses  ·  {run}", x=0.01, ha="left", fontsize=14, fontweight="bold", color=INK)
    fig.text(0.01, 0.905, f"PHN-{args['solver'].upper()}, {args['iterations']} steps, batch {args['batch_size']}. "
             f"Logged every {args['log_interval']} steps, one batch and one random ray per point.",
             fontsize=9.5, color=INK_2)
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.88))
    pdf.savefig(fig, facecolor=SURFACE)
    plt.close(fig)


@torch.no_grad()
def activations(hnet: RayHypernet, z_0: torch.Tensor, ray: tuple[float, float]) -> list[np.ndarray]:
    """Mean |activation| over channels for conv 1, conv 2 and conv 3 (delta): (B, 32, 32) each."""
    w = hnet(torch.tensor(ray, dtype=torch.float32, device=z_0.device))
    h1 = F.relu(F.conv2d(z_0, w["w0"], w["b0"], padding=1))
    h2 = F.relu(F.conv2d(h1, w["w1"], w["b1"], padding=1))
    delta = F.conv2d(h2, w["w2"], w["b2"], padding=1)
    if hnet.max_delta is not None:
        delta = hnet.max_delta * torch.tanh(delta / hnet.max_delta)
    return [t.abs().mean(1).cpu().numpy() for t in (h1, h2, delta)]


def ray_profile_page(pdf, run: str, points: list[dict], maps: list[list[np.ndarray]]) -> None:
    r_pen = [p["ray_penalty"] for p in points]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), facecolor=SURFACE, constrained_layout=True)
    for layer, ax in enumerate(axes):
        style(ax, "r_penalty", "mean |activation|")
        values = [float(maps[i][layer].mean()) for i in range(len(points))]
        ax.plot(r_pen, values, color=SERIES[0], linewidth=2, marker="o", markersize=7,
                markeredgecolor=SURFACE, markeredgewidth=1.5)
        ax.set_title(LAYERS[layer], loc="left", fontsize=11, color=INK)
        ax.set_ylim(bottom=0)
    fig.suptitle(f"Activation strength along the ray  ·  {run}", x=0.01, ha="left",
                 fontsize=14, fontweight="bold", color=INK)
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.9))
    pdf.savefig(fig, facecolor=SURFACE)
    plt.close(fig)


def sample_page(pdf, name: str, clean: np.ndarray, z0_map: np.ndarray, outputs: list[np.ndarray],
                maps: list[list[np.ndarray]], points: list[dict]) -> None:
    cols = len(points) + 1
    fig, axes = plt.subplots(4, cols, figsize=(1.75 * cols + 1.4, 4 * 1.95 + 1.2), facecolor=SURFACE,
                             constrained_layout=True)
    for ax in axes.flat:
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0][0].imshow(clean)
    axes[0][0].set_title("clean", fontsize=9, color=INK)
    for i, p in enumerate(points, 1):
        axes[0][i].imshow(outputs[i - 1])
        axes[0][i].set_title(f"r_pen {p['ray_penalty']:.2f}\n{p['psnr_db']:.1f} dB", fontsize=8.5, color=INK)
    axes[1][0].imshow(z0_map, cmap=SEQ)
    axes[1][0].set_xlabel("input |z₀|", fontsize=8, color=INK_2)
    axes[2][0].axis("off"); axes[3][0].axis("off")
    axes[0][0].set_ylabel("output", fontsize=9, color=INK)
    for layer in range(3):
        row = layer + 1
        vmax = float(np.percentile(np.stack([maps[i][layer] for i in range(len(points))]), 99)) or 1.0
        for i in range(len(points)):
            image = axes[row][i + 1].imshow(maps[i][layer], cmap=SEQ, vmin=0, vmax=vmax)
        axes[row][1].set_ylabel(LAYERS[layer], fontsize=9, color=INK)
        bar = fig.colorbar(image, ax=list(axes[row][1:]), fraction=0.012, pad=0.01)
        bar.ax.tick_params(colors=INK_2, labelsize=7)
    fig.suptitle(f"Activation maps per ray  ·  {name}", x=0.01, ha="left", fontsize=13,
                 fontweight="bold", color=INK)
    fig.text(0.01, 0.955, "Mean |activation| over channels on the 32×32 latent grid; one shared scale "
             "per layer so rays are comparable.", fontsize=8.5, color=INK_2)
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.94))
    pdf.savefig(fig, facecolor=SURFACE)
    plt.close(fig)


def main(argv=None) -> None:
    args = parse_args(argv)
    run_dir = args.output_dir / "phn" / args.run_name
    manifest = json.loads((run_dir / "phn_run.json").read_text())
    front = load_front(args.output_dir, args.run_name)
    points = sparse(front["points"], args.rays)
    ray_dirs = [Path(p["run_dir"]) for p in points]
    checkpoint = torch.load(run_dir / "hnet.pt", map_location=args.device)
    hnet = RayHypernet(**checkpoint["config"]).to(args.device).eval()
    hnet.load_state_dict(checkpoint["state_dict"])

    dataset = LabelledImages(args.data_dir, (cfg.W, cfg.H))
    index = np.linspace(0, len(dataset) - 1, args.samples).round().astype(int)
    vae = load_vae(args.device)
    x = torch.stack([dataset[i][0] for i in index]).to(args.device)
    with torch.no_grad():
        z_0 = vae_encode(vae, x)
    maps = [activations(hnet, z_0, (p["ray_attack"], p["ray_penalty"])) for p in points]

    destination = run_dir / "diagnostics.pdf"
    with PdfPages(destination) as pdf:
        loss_page(pdf, args.run_name, manifest, read_log(run_dir))
        ray_profile_page(pdf, args.run_name, points, maps)
        for k, i in enumerate(index):
            path = dataset.paths[i]
            with Image.open(path) as handle:
                clean = np.asarray(handle.convert("RGB").resize((cfg.W, cfg.H)))
            outputs = []
            for ray_dir in ray_dirs:
                with Image.open(ray_dir / "images" / f"{path.stem}_adversarial.png") as handle:
                    outputs.append(np.asarray(handle.convert("RGB")))
            per_ray = [[maps[r][layer][k] for layer in range(3)] for r in range(len(points))]
            sample_page(pdf, path.name, clean, z_0[k].abs().mean(0).cpu().numpy(), outputs, per_ray, points)
    print(destination)


if __name__ == "__main__":
    main()
