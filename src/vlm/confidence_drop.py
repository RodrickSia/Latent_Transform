"""Confidence drop of the true class for zero-shot ImageNet runs, on clean-correct images only.

Same definitions as src/confidence_drop.py, with each target scored as a zero-shot ImageNet classifier
(the prompt-ensembled class embeddings of vlm.evaluate):
    ACD = mean[ p_clean(y) - p_adv(y) ],  RCD = mean[ (p_clean(y) - p_adv(y)) / p_clean(y) ]
over the images the target classifies correctly when clean. Clean images are resized to cfg.W x cfg.H
first, as in vlm.evaluate. Writes <run>/confidence_drop.json per run.

Usage: PYTHONPATH=src uv run python -m vlm.confidence_drop --runs <run dir> ...
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import config as cfg
from batch_eval import _Images
from vlm.models import VLM_TARGETS, ZeroShotHead, load_vlm
from vlm.text import zeroshot_weights


@torch.inference_mode()
def true_class_probs(head, preprocessing, paths, labels: torch.Tensor, device, resize, batch_size=64, workers=8):
    loader = DataLoader(_Images(paths, preprocessing, resize), batch_size=batch_size, num_workers=workers,
                        pin_memory=str(device).startswith("cuda"))
    probs, preds, i = [], [], 0
    for batch in loader:
        out = head(batch.to(device, non_blocking=True)).float().softmax(1).cpu()
        lab = labels[i:i + len(out)]
        probs.append(out[torch.arange(len(out)), lab].numpy())
        preds.append(out.argmax(1).numpy())
        i += len(out)
    return np.concatenate(probs), np.concatenate(preds)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", type=Path, required=True)
    ap.add_argument("--device", default=cfg.DEVICE)
    args = ap.parse_args()
    stems = sorted(p.stem for p in cfg.IMAGENET_DIR.glob("*_label*.png"))
    labels = torch.tensor([int(s.rsplit("_label", 1)[1]) for s in stems])
    results = {run: {} for run in args.runs}
    for name in VLM_TARGETS:
        vlm = load_vlm(name, args.device)
        head = ZeroShotHead(vlm, zeroshot_weights(vlm)).to(args.device).eval()
        pc, pred = true_class_probs(head, vlm.preprocessing, [cfg.IMAGENET_DIR / f"{s}.png" for s in stems],
                                    labels, args.device, resize=True)
        keep = pred == labels.numpy()
        for run in args.runs:
            pa, _ = true_class_probs(head, vlm.preprocessing, [run / "images" / f"{s}_adversarial.png" for s in stems],
                                     labels, args.device, resize=False)
            c, a = pc[keep], pa[keep]
            results[run][name] = dict(n_clean_correct=int(keep.sum()), p_clean=float(c.mean()), p_adv=float(a.mean()),
                                      acd=float((c - a).mean()), rcd=float(((c - a) / c).mean()))
            (run / "confidence_drop.json").write_text(json.dumps(results[run], indent=1))
        print(f"scored {name}", flush=True)
        del head, vlm
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
