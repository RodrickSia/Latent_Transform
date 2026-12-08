"""PDF report of a PHN run: the front, per-ray metrics, and sample outputs of every ray.

    PYTHONPATH=src python -m phn_attack.report --run-name phn_ls_l2_pixel_1k

Pages:
    1. The front (same figure as plot_front).
    2. Metrics per ray.
    3+. Samples: the clean image, then the output of each ray, with the surrogate's
        prediction under every image.
    Then the same samples as |adversarial - clean|, amplified, to show where each
    ray changes the image.
Written to outputs/phn/<run>/report.pdf.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image

import config as cfg
from analyze_run import class_names
from phn_attack.plot_front import INK, INK_2, SURFACE, load_front, make_figure, sparse


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-name", required=True)
    p.add_argument("--output-dir", type=Path, default=cfg.OUTPUT_DIR)
    p.add_argument("--data-dir", type=Path, default=cfg.IMAGENET_DIR)
    p.add_argument("--samples", type=int, default=8, help="Images shown, spread evenly over the evaluation set.")
    p.add_argument("--per-page", type=int, default=4)
    p.add_argument("--rays", type=int, default=7, help="Evenly spaced rays shown in the image grids (0 = all).")
    p.add_argument("--amplify", type=float, default=4.0, help="Multiplier for the difference pages.")
    return p.parse_args(argv)


def read_predictions(ray_dir: Path, surrogate: str) -> dict[str, dict[str, str]]:
    with (ray_dir / f"{surrogate}_predictions.csv").open(newline="", encoding="utf-8") as handle:
        return {row["image"]: row for row in csv.DictReader(handle)}


def short(name: str, limit: int = 18) -> str:
    name = name.split(",")[0]
    return name if len(name) <= limit else name[: limit - 1] + "…"


def metrics_page(pdf, run: str, front: dict) -> None:
    surrogate = front["surrogate"]
    rows = [[
        f"{p['ray_attack']:.2f}", f"{p['ray_penalty']:.2f}", f"{p['psnr_db']:.2f}",
        f"{p['l1_mean_abs_error_255']:.1f}", f"{p['l2_rmse_255']:.1f}", f"{p['linf_255']:.0f}",
        f"{p['asr_pct'][surrogate]:.1f}", f"{p['mean_transfer_asr_pct']:.1f}",
    ] for p in front["points"]]
    header = ["r_attack", "r_penalty", "PSNR dB", "L1 /255", "L2 RMSE /255", "L∞ /255",
              f"white-box ASR %\n({surrogate})", "mean transfer\nASR %"]
    fig = plt.figure(figsize=(11.7, 8.3), facecolor=SURFACE)
    fig.text(0.06, 0.93, f"Metrics per ray  ·  {run}", fontsize=15, fontweight="bold", color=INK)
    fig.text(0.06, 0.895, f"PHN-{front['solver'].upper()}, surrogate {surrogate}. Transfer = mean over the 8 "
             "non-surrogate targets. Higher PSNR = less visible.", fontsize=10, color=INK_2)
    ax = fig.add_axes((0.06, 0.35, 0.88, 0.5))
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=header, loc="upper center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2.0)
    for (r, _), cell in table.get_celld().items():
        cell.set_edgecolor("#e4e3df")
        cell.set_text_props(color=INK if r else INK_2, fontweight="bold" if r == 0 else "normal")
        cell.set_facecolor(SURFACE)
    pdf.savefig(fig, facecolor=SURFACE)
    plt.close(fig)


def grid_page(pdf, title: str, subtitle: str, names: list[str], columns: list[tuple[str, callable]],
              captions: callable) -> None:
    rows, cols = len(names), len(columns)
    fig, axes = plt.subplots(rows, cols, figsize=(1.75 * cols + 0.6, 2.4 * rows + 1.3),
                             facecolor=SURFACE, squeeze=False)
    fig.text(0.02, 1 - 0.35 / (2.4 * rows + 1.3), title, fontsize=13, fontweight="bold", color=INK, va="top")
    fig.text(0.02, 1 - 0.75 / (2.4 * rows + 1.3), subtitle, fontsize=8.5, color=INK_2, va="top")
    for c, (heading, _) in enumerate(columns):
        axes[0][c].set_title(heading, fontsize=8.5, color=INK, pad=6)
    for r, name in enumerate(names):
        for c, (_, image_fn) in enumerate(columns):
            ax = axes[r][c]
            ax.imshow(image_fn(name))
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_xlabel(captions(name, c), fontsize=6.8, color=INK_2, labelpad=3)
    fig.tight_layout(rect=(0, 0, 1, 1 - 1.1 / (2.4 * rows + 1.3)), h_pad=1.8, w_pad=0.3)
    pdf.savefig(fig, facecolor=SURFACE)
    plt.close(fig)


def main(argv=None) -> None:
    args = parse_args(argv)
    run_dir = args.output_dir / "phn" / args.run_name
    front = load_front(args.output_dir, args.run_name)
    surrogate = front["surrogate"]
    points = sparse(front["points"], args.rays)
    ray_dirs = [Path(p["run_dir"]) for p in points]
    labels = class_names()
    predictions = [read_predictions(d, surrogate) for d in ray_dirs]

    all_names = sorted(predictions[0])
    index = np.linspace(0, len(all_names) - 1, min(args.samples, len(all_names))).round().astype(int)
    names = [all_names[i] for i in index]
    size = (cfg.W, cfg.H)

    def clean(name):
        with Image.open(args.data_dir / name) as handle:
            return np.asarray(handle.convert("RGB").resize(size))

    def adversarial(ray_index):
        def load(name):
            with Image.open(ray_dirs[ray_index] / "images" / f"{Path(name).stem}_adversarial.png") as handle:
                return np.asarray(handle.convert("RGB"))
        return load

    def difference(ray_index):
        def load(name):
            delta = np.abs(adversarial(ray_index)(name).astype(np.float32) - clean(name).astype(np.float32))
            return np.clip(delta * args.amplify, 0, 255).astype(np.uint8)
        return load

    def caption(name, column):
        row = predictions[0][name]
        if column == 0:
            return f"true: {short(labels[int(row['label'])])}\npred: {short(labels[int(row['clean_prediction'])])}"
        row = predictions[column - 1][name]
        verdict = "fooled" if row["attack_success"] == "True" else "not fooled"
        return f"{verdict}\npred: {short(labels[int(row['adversarial_prediction'])])}"

    headings = [f"r_pen {p['ray_penalty']:.2f}\n{p['psnr_db']:.1f} dB" for p in points]
    sample_columns = [("clean", clean)] + [(h, adversarial(i)) for i, h in enumerate(headings)]
    diff_columns = [("clean", clean)] + [(h, difference(i)) for i, h in enumerate(headings)]

    destination = run_dir / "report.pdf"
    with PdfPages(destination) as pdf:
        fig = make_figure([front])
        pdf.savefig(fig, facecolor=SURFACE)
        plt.close(fig)
        metrics_page(pdf, args.run_name, front)
        chunks = [names[i:i + args.per_page] for i in range(0, len(names), args.per_page)]
        for k, chunk in enumerate(chunks, 1):
            grid_page(pdf, f"Samples from each ray  ({k}/{len(chunks)})",
                      f"Clean image, then the output of every ray from attack-heavy (left) to penalty-heavy "
                      f"(right). Captions: surrogate ({surrogate}) prediction.",
                      chunk, sample_columns, caption)
        for k, chunk in enumerate(chunks, 1):
            grid_page(pdf, f"Where each ray changes the image  ({k}/{len(chunks)})",
                      f"|adversarial − clean| × {args.amplify:g}; black = unchanged.",
                      chunk, diff_columns, caption)
    print(destination)


if __name__ == "__main__":
    main()
