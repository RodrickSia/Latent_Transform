"""Overlap between the attack's difference map |delta| and object masks.

The explain map is the same one the insertion/deletion test uses (explainability.eval.importance_order):
|adversarial - clean| summed over R, G, B at 256 x 256. Each map is turned into a binary region by keeping
its top-k pixels, and compared with the object mask:

  * equal-area IoU: k = number of mask pixels, so the region is as large as the object (main number);
  * top-10 % / top-25 % IoU: fixed region sizes;
  * mIoU (2 classes): mean of the object IoU and the background IoU at equal area;
  * energy in mask: share of the total |delta| that falls inside the mask;
  * pointing game: whether the single most changed pixel lies inside the mask.
With --sigmas, each map is also scored after Gaussian smoothing (same kernel as the insertion/deletion test).

Baselines on the same masks: a random map (seeded) and a centred Gaussian map.
Masks: ImageNet-S ground-truth object masks (data/imagenet_eval_masks/imagenet_s; 265 of the 1,000 images).

Usage: python -m explainability.mask_iou --runs <run dir> ... --out results/mask_iou.json
"""
import argparse
import json
from pathlib import Path

import math

import numpy as np
import torch
from torchvision.transforms.functional import gaussian_blur

from explainability.eval import load_rgb

SIZE = 256
MASKS = {"imagenet_s": Path("data/imagenet_eval_masks/imagenet_s")}
DATA = Path("data/imagenet_eval")


def load_mask(kind: str, stem: str) -> np.ndarray | None:
    path = MASKS[kind] / f"{stem}.png"
    if not path.exists():
        return None
    from PIL import Image
    m = np.asarray(Image.open(path).convert("L").resize((SIZE, SIZE), Image.NEAREST)) > 127
    return m if 0 < m.sum() < m.size else None


def top_region(score: np.ndarray, k: int) -> np.ndarray:
    flat = score.ravel()
    region = np.zeros(flat.size, bool)
    region[np.argpartition(-flat, k - 1)[:k]] = True
    return region


def iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / max((a | b).sum(), 1))


def scores(score: np.ndarray, mask: np.ndarray) -> dict:
    m = mask.ravel()
    k = int(m.sum())
    eq = top_region(score, k)
    out = dict(iou=iou(eq, m), miou2=(iou(eq, m) + iou(~eq, ~m)) / 2,
               iou10=iou(top_region(score, int(0.10 * m.size)), m), iou25=iou(top_region(score, int(0.25 * m.size)), m),
               energy=float(score.ravel()[m].sum() / max(score.sum(), 1e-12)), point=float(m[int(np.argmax(score.ravel()))]))
    return out


def smooth(delta: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing of the map, the same kernel as explainability.eval.importance_order."""
    if sigma <= 0:
        return delta
    size = 2 * math.ceil(3 * sigma) + 1
    return gaussian_blur(torch.from_numpy(delta)[None, None], kernel_size=[size, size], sigma=[sigma, sigma])[0, 0].numpy()


def centre_map() -> np.ndarray:
    y, x = np.mgrid[:SIZE, :SIZE]
    s = SIZE / 4
    return np.exp(-(((x - SIZE / 2 + 0.5) ** 2 + (y - SIZE / 2 + 0.5) ** 2) / (2 * s * s)))


def summarize(rows: list[dict]) -> dict:
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]} | {"n": len(rows)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.0], help="Gaussian smoothing of |delta|; 0 = raw map")
    args = ap.parse_args()

    stems = sorted(p.stem for p in DATA.glob("*_label*.png"))
    masks = {kind: {s: m for s in stems if (m := load_mask(kind, s)) is not None} for kind in MASKS}
    result = {"masks": {k: len(v) for k, v in masks.items()}, "runs": {}, "baselines": {}}

    rng = np.random.default_rng(0)
    centre = centre_map()
    for kind, ms in masks.items():
        result["baselines"][kind] = {
            "random": summarize([scores(rng.random((SIZE, SIZE)), m) for m in ms.values()]),
            "centre": summarize([scores(centre, m) for m in ms.values()]),
        }

    for run in args.runs:
        run = Path(run)
        per = {(kind, sg): [] for kind in MASKS for sg in args.sigmas}
        per_image = {sg: {} for sg in args.sigmas}
        for adv_path in sorted((run / "images").glob("*_adversarial.png")):
            stem = adv_path.name.removesuffix("_adversarial.png")
            if not any(stem in ms for ms in masks.values()):
                continue
            clean = load_rgb(DATA / f"{stem}.png", (SIZE, SIZE))
            adv = load_rgb(adv_path)
            delta = (adv - clean).abs().sum(0).numpy()
            for sg in args.sigmas:
                d = smooth(delta, sg)
                for kind, ms in masks.items():
                    if stem in ms:
                        sc = scores(d, ms[stem])
                        per[(kind, sg)].append(sc)
                        per_image[sg][stem] = round(sc["iou"], 4)
        for sg in args.sigmas:
            name = run.name if sg == 0 else f"{run.name}_smooth{sg:g}"
            result["runs"][name] = {kind: summarize(per[(kind, sg)]) for kind in MASKS if per[(kind, sg)]}
            result["runs"][name]["sigma"] = sg
            result["runs"][name]["per_image_iou"] = per_image[sg]
            r = result["runs"][name]
            print(name, {k: (round(r[k]["iou"], 4), r[k]["n"]) for k in MASKS if k in r}, flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
