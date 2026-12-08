# Plot the mean deletion / insertion curves saved by explainability.eval
#
#     uv run python -m explainability.plot_curves --run resnet50_ce_none_pixel

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from explainability.eval import OUT_DIR, RUN_DIR
from phn_attack.plot_front import GRID, INK, INK_2, SERIES, SURFACE, style

LABELS = {"map": "diff map |adv − clean|", "random": "random order"}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", default=RUN_DIR.name)
    p.add_argument("--model", default="resnet50", help="Classifier the curves were scored with (title only).")
    args = p.parse_args()
    run_dir = OUT_DIR / args.run
    curves = np.load(run_dir / "curves.npz")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), facecolor=SURFACE)
    for ax, mode, hint in zip(axes, ("deletion", "insertion"), ("lower is better", "higher is better")):
        style(ax, "fraction of pixels " + ("turned black" if mode == "deletion" else "put back"),
              "softmax prob. of clean prediction")
        for name, color in zip(("map", "random"), SERIES):
            c = curves[f"{mode}_{name}"]
            x = np.linspace(0, 1, c.shape[1])
            mean, se = c.mean(0), c.std(0) / np.sqrt(len(c))
            auc = float(np.mean([np.trapezoid(row, x) for row in c]))
            ax.fill_between(x, mean - se, mean + se, color=color, alpha=0.18, linewidth=0)
            ax.plot(x, mean, color=color, linewidth=2, label=f"{LABELS[name]}  (AUC {auc:.3f})")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, None)
        ax.legend(frameon=False, fontsize=9, labelcolor=INK_2)
        ax.set_title(f"{mode.capitalize()}  ({hint})", loc="left", fontsize=11, color=INK, pad=10)
    n = len(curves["deletion_map"])
    fig.suptitle(f"Faithfulness of the adversarial diff map, {args.model}, {n} images, {run_dir.name}",
                 x=0.06, ha="left", fontsize=13, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0.02, 0, 1, 0.93))
    out = run_dir / "auc_curves.png"
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    print(out)


if __name__ == "__main__":
    main()
