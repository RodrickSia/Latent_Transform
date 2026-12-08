"""Pick the ImageNet-S919 validation masks for the evaluation images.

Evaluation image `<row>_label<k>.png` is official validation image ILSVRC2012_val_{row+1:08d}
(checked: all 1,000 labels match the official validation synset list). ImageNet-S masks store
the class id as R + 256*G, with 0 = other category and 1000 = ignored. Writes, per image with a mask:
  <stem>.png      binary object mask (255 = any annotated class), original image size
  <stem>_raw.png  the original ImageNet-S annotation
and index.json with the mapping for all images (has_mask, class ids, object area).
ImageNet-S covers 12,419 of the 50,000 validation images, so only part of the set gets a mask.
"""
import argparse, json, shutil
from pathlib import Path

import numpy as np
from PIL import Image


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--masks", type=Path, required=True, help="ImageNetS919/validation-segmentation")
    p.add_argument("--val-synsets", type=Path, required=True, help="official validation synset list (50,000 lines)")
    p.add_argument("--images", type=Path, default=Path("data/imagenet_eval"))
    p.add_argument("--out", type=Path, default=Path("data/imagenet_eval_masks/imagenet_s"))
    a = p.parse_args()
    syn = a.val_synsets.read_text().split()
    avail = {f.stem: f for f in a.masks.glob("*/*.png")}
    a.out.mkdir(parents=True, exist_ok=True)
    meta = {}
    for f in sorted(a.images.glob("*_label*.png")):
        row = int(f.stem.split("_")[0])
        vid = f"ILSVRC2012_val_{row + 1:08d}"
        rec = {"val_id": vid, "synset": syn[row], "has_mask": vid in avail}
        if vid in avail:
            src = avail[vid]
            seg = np.asarray(Image.open(src).convert("RGB")).astype(np.int32)
            ids = seg[..., 1] * 256 + seg[..., 0]
            if Image.open(f).size != (seg.shape[1], seg.shape[0]):
                raise ValueError(f"Size mismatch between {f} and {src}")
            fg = (ids > 0) & (ids < 1000)
            Image.fromarray((fg * 255).astype(np.uint8), "L").save(a.out / f"{f.stem}.png")
            shutil.copy(src, a.out / f"{f.stem}_raw.png")
            rec.update(folder=src.parent.name, class_ids=sorted(int(x) for x in np.unique(ids) if 0 < x < 1000),
                       fg_fraction=float(fg.mean()), ignored_fraction=float((ids == 1000).mean()))
        meta[f.stem] = rec
    (a.out / "index.json").write_text(json.dumps(meta, indent=1))
    print("masks for", sum(m["has_mask"] for m in meta.values()), "of", len(meta), "images ->", a.out)


if __name__ == "__main__":
    main()
