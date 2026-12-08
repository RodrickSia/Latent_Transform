"""Plot one or more PHN fronts (from ``phn_attack.evaluate``).

    PYTHONPATH=src python -m phn_attack.plot_front --run-name phn_ls_l2_pixel_1k [--run-name ...]

Left:  mean transfer ASR vs perturbation size (PSNR). Each hypernetwork front is a
       line through its rays (numbers are r_penalty); the star is the paper's RN50
       row (Table 1).
Right: ASR along the ray, so the shape of the trade-off is visible.
Colors are the first three slots of the validated reference palette (all-pairs safe).
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config as cfg
from analyze_run import PAPER_ASR, PAPER_PSNR_DB

SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]  # blue, orange, aqua
MARKERS = ["o", "s", "^"]


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-name", nargs="+", required=True)
    p.add_argument("--output-dir", type=Path, default=cfg.OUTPUT_DIR)
    p.add_argument("--out", type=Path)
    args = p.parse_args(argv)
    if len(args.run_name) > len(SERIES):
        p.error(f"At most {len(SERIES)} fronts per plot (validated all-pairs palette).")
    return args


def load_front(output_dir: Path, name: str) -> dict:
    data = json.loads((output_dir / "phn" / name / "front.json").read_text())
    pts = sorted(data["front"], key=lambda r: r["ray_penalty"])
    return {"name": name, "solver": data["solver"], "surrogate": data["surrogate"], "points": pts}


def sparse(points: list, n: int) -> list:
    """Keep n evenly spaced rays (always the first and the last)."""
    if n <= 0 or n >= len(points):
        return points
    return [points[i] for i in np.linspace(0, len(points) - 1, n).round().astype(int)]


def style(ax, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.set_xlabel(xlabel, color=INK_2, fontsize=10)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=10)


def label_points(ax, xs, ys, texts, color, min_gap_px=26):
    """Label r_penalty on points, skipping labels that would collide."""
    placed = []
    for x, y, text in zip(xs, ys, texts):
        px, py = ax.transData.transform((x, y))
        if any(math.hypot(px - qx, py - qy) < min_gap_px for qx, qy in placed):
            continue
        placed.append((px, py))
        ax.annotate(text, (x, y), textcoords="offset points", xytext=(6, 7), fontsize=8, color=color)


def make_figure(fronts: list[dict]):
    surrogate = fronts[0]["surrogate"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(13.2, 5.4), facecolor=SURFACE,
                                      gridspec_kw={"width_ratios": [1.25, 1]})

    # ---- left: transfer ASR vs PSNR
    style(left, "PSNR (dB)   → less visible perturbation", "mean transfer ASR (%), 8 non-surrogate targets")
    paper = sum(v for k, v in PAPER_ASR[surrogate].items() if k != surrogate) / (len(PAPER_ASR[surrogate]) - 1) \
        if surrogate in PAPER_ASR else None
    if paper is not None:
        left.scatter([PAPER_PSNR_DB], [paper], marker="*", s=230, color=INK, zorder=4, label="paper (Table 1)")
    for front, color, marker in zip(fronts, SERIES, MARKERS):
        pts = front["points"]
        xs = [r["psnr_db"] for r in pts]
        ys = [r["mean_transfer_asr_pct"] for r in pts]
        left.plot(xs, ys, color=color, linewidth=2, marker=marker, markersize=8,
                  markeredgecolor=SURFACE, markeredgewidth=2, label=f"PHN-{front['solver'].upper()}  {front['name']}", zorder=3)
    left.set_ylim(0, 105)
    left.set_xlim(min(left.get_xlim()[0], 6), max(left.get_xlim()[1], 29))
    for front, color in zip(fronts, SERIES):
        pts = front["points"]
        label_points(left, [r["psnr_db"] for r in pts], [r["mean_transfer_asr_pct"] for r in pts],
                     [f"{r['ray_penalty']:.2f}" for r in pts], color)
    left.legend(loc="lower left", frameon=False, fontsize=9, labelcolor=INK_2)
    left.set_title("Trade-off  (numbers = r_penalty of each ray)", loc="left", fontsize=11, color=INK, pad=10)

    # ---- right: ASR along the ray
    style(right, "r_penalty   (0 = attack only → 1 = penalty only)", "ASR (%)")
    for front, color, marker in zip(fronts, SERIES, MARKERS):
        pts = front["points"]
        x = [r["ray_penalty"] for r in pts]
        right.plot(x, [r["mean_transfer_asr_pct"] for r in pts], color=color, linewidth=2, marker=marker,
                   markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5, label=f"{front['name']}: transfer")
        right.plot(x, [r["asr_pct"][surrogate] for r in pts], color=color, linewidth=1.6, linestyle=(0, (4, 3)),
                   label=f"{front['name']}: white-box ({surrogate})")
    right.set_ylim(0, 105)
    right.legend(loc="upper right", frameon=False, fontsize=8.5, labelcolor=INK_2)
    right.set_title("ASR along the ray", loc="left", fontsize=11, color=INK, pad=10)

    rays = len(fronts[0]["points"])
    fig.suptitle("Pareto front of the latent attack", x=0.06, ha="left", fontsize=14, color=INK, fontweight="bold")
    fig.text(0.06, 0.915, f"surrogate {surrogate}; {rays} rays per front. Higher and further right is better.",
             ha="left", fontsize=9.5, color=INK_2)
    fig.tight_layout(rect=(0.02, 0, 1, 0.9))
    return fig


def main(argv=None) -> None:
    args = parse_args(argv)
    fig = make_figure([load_front(args.output_dir, n) for n in args.run_name])
    out = args.out or args.output_dir / "phn" / f"front_{'_'.join(args.run_name)}.png"
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    print(out)


if __name__ == "__main__":
    main()
