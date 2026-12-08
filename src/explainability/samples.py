# Save deletion / insertion frames for a spread of images, one sheet per image.
#
#     uv run python -m explainability.samples --count 200
#
# Each sheet (results/<run>/samples/<stem>.png):
#   row 1: clean | adversarial | diff map | deletion at 5, 10, 20, 50 % of pixels
#   row 2:       (blank)                   | insertion at 5, 10, 20, 50 % of pixels
# Under each frame: resnet50 softmax probability of the class it predicts on the clean image.

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

import config as cfg
from explainability.eval import OUT_DIR, RUN_DIR, curve_images, importance_order, load_rgb, load_samples
from models import load_classifier

FRACTIONS = (0.05, 0.1, 0.2, 0.5)
CAPTION = 30  # pixels of text under each tile


def to_pil(image: torch.Tensor) -> Image.Image:
    array = (image.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
    return Image.fromarray(array)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=Path, default=RUN_DIR)
    p.add_argument("--count", type=int, default=200)
    p.add_argument("--device", default=cfg.DEVICE)
    args = p.parse_args()

    out_dir = OUT_DIR / args.run_dir.name / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    model, preprocessing, _ = load_classifier("resnet50", args.device)
    samples = load_samples(args.run_dir)
    # spread evenly over the whole set
    index = np.linspace(0, len(samples) - 1, min(args.count, len(samples))).round().astype(int)

    for n, i in enumerate(index, 1):
        clean_path, adversarial_path = samples[i]
        clean = load_rgb(clean_path, (cfg.W, cfg.H)).to(args.device)
        adversarial = load_rgb(adversarial_path).to(args.device)
        order = importance_order(clean, adversarial)
        ks = torch.tensor([int(f * order.numel()) for f in FRACTIONS], device=args.device)
        deletion = curve_images(clean, order, ks, "deletion")
        insertion = curve_images(clean, order, ks, "insertion")

        with torch.inference_mode():
            probs = model(preprocessing(torch.cat([clean[None], adversarial[None], deletion, insertion]))).softmax(1)
        target = int(probs[0].argmax())
        p_clean, p_adv = probs[:2, target].tolist()
        p_del = probs[2:2 + len(ks), target].tolist()
        p_ins = probs[2 + len(ks):, target].tolist()

        # diff map shown raw: |adv - clean| summed over RGB, scaled so 255 = 3*255 change (no peak normalising)
        diff = (adversarial - clean).abs().sum(0, keepdim=True).div(3).expand(3, -1, -1)

        row1 = [(to_pil(clean), f"clean  p={p_clean:.2f}"),
                (to_pil(adversarial), f"adversarial  p={p_adv:.2f}"),
                (to_pil(diff * 4), "diff map x4")]
        row1 += [(to_pil(img), f"del {int(f * 100)}%  p={pr:.2f}") for img, f, pr in zip(deletion, FRACTIONS, p_del)]
        row2 = [(None, ""), (None, ""), (None, "")]
        row2 += [(to_pil(img), f"ins {int(f * 100)}%  p={pr:.2f}") for img, f, pr in zip(insertion, FRACTIONS, p_ins)]

        w, h = cfg.W, cfg.H
        sheet = Image.new("RGB", (w * len(row1), 2 * (h + CAPTION)), "white")
        draw = ImageDraw.Draw(sheet)
        for r, row in enumerate((row1, row2)):
            for c, (tile, text) in enumerate(row):
                x, y = c * w, r * (h + CAPTION)
                if tile is not None:
                    sheet.paste(tile, (x, y))
                draw.text((x + 6, y + h + 8), text, fill="black")
        sheet.save(out_dir / f"{clean_path.stem}.png")
        print(f"{n}/{len(index)} {clean_path.name}", flush=True)
    print(f"-> {out_dir}")


if __name__ == "__main__":
    main()
