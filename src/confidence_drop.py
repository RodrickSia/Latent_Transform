"""Confidence drop of the true class, on clean-correct images only.

For every run and every evaluation model, over the images that model classifies correctly when clean:
    ACD (absolute confidence drop) = mean[ p_clean(y) - p_adv(y) ]
    RCD (relative confidence drop) = mean[ (p_clean(y) - p_adv(y)) / p_clean(y) ]
p(y) is the softmax probability of the true ImageNet label. Images are scored with the attack-matched
evaluation preprocessing (models.load_classifier); clean images are resized to cfg.W x cfg.H first,
as in batch_eval.clean_predictions. A positive drop means the attack lowered the true-class confidence.

Writes <run>/confidence_drop.json per run and a summary (one row per run, ACD/RCD averaged over the
8 non-surrogate models) to outputs/confidence_drop_all_runs.json.

Usage: PYTHONPATH=src uv run python src/confidence_drop.py [--runs <run dir> ...] [--force]
Without --runs, every run under outputs/resnet50 and outputs/vit_b_16 with >= 200 adversarial images
and a results_attackview.json is scored.
"""

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import config as cfg
from models import TARGETS, load_classifier

SUMMARY = cfg.OUTPUT_DIR / "confidence_drop_all_runs.json"


@torch.inference_mode()
def true_class_probs(model, preprocessing, paths: list[Path], labels: torch.Tensor, device: str,
                     resize: bool, batch_size: int = 25) -> tuple[np.ndarray, np.ndarray]:
    """(p(true label), top-1 prediction) for each image."""
    probs, preds = [], []
    for i in range(0, len(paths), batch_size):
        batch = []
        for p in paths[i:i + batch_size]:
            image = Image.open(p).convert("RGB")
            batch.append(preprocessing(image.resize((cfg.W, cfg.H)) if resize else image))
        out = model(torch.stack(batch).to(device)).softmax(1).cpu()
        lab = labels[i:i + batch_size]
        probs.append(out[torch.arange(len(lab)), lab].numpy())
        preds.append(out.argmax(1).numpy())
    return np.concatenate(probs), np.concatenate(preds)


def find_runs() -> list[Path]:
    runs = []
    for d in sorted(glob.glob(str(cfg.OUTPUT_DIR / "resnet50" / "*" / "images"))
                    + glob.glob(str(cfg.OUTPUT_DIR / "vit_b_16" / "*" / "images"))):
        run = Path(d).parent
        if len(glob.glob(d + "/*_adversarial.png")) >= 200 and (run / "results_attackview.json").exists():
            runs.append(run)
    return runs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", type=Path)
    ap.add_argument("--force", action="store_true", help="Recompute runs that already have confidence_drop.json.")
    ap.add_argument("--device", default=cfg.DEVICE)
    args = ap.parse_args()
    runs = args.runs or find_runs()
    def done(run: Path) -> bool:
        path = run / "confidence_drop.json"
        return path.exists() and all(m in json.loads(path.read_text()) for m in TARGETS)

    todo = [r for r in runs if args.force or not done(r)]
    print(f"{len(runs)} runs, {len(todo)} to score", flush=True)

    stems_all = sorted(p.stem for p in cfg.IMAGENET_DIR.glob("*_label*.png"))
    for name in TARGETS:
        if not todo:
            break
        model, preprocessing, _ = load_classifier(name, args.device)
        labels_all = torch.tensor([int(s.rsplit("_label", 1)[1]) for s in stems_all])
        clean_p, clean_pred = true_class_probs(model, preprocessing, [cfg.IMAGENET_DIR / f"{s}.png" for s in stems_all],
                                               labels_all, args.device, resize=True)
        clean = {s: (float(p), int(q) == int(l)) for s, p, q, l in zip(stems_all, clean_p, clean_pred, labels_all)}
        for run in todo:
            stems = sorted(p.name.removesuffix("_adversarial.png") for p in (run / "images").glob("*_adversarial.png"))
            labels = torch.tensor([int(s.rsplit("_label", 1)[1]) for s in stems])
            adv_p, _ = true_class_probs(model, preprocessing, [run / "images" / f"{s}_adversarial.png" for s in stems],
                                        labels, args.device, resize=False)
            keep = [i for i, s in enumerate(stems) if clean[s][1]]          # clean-correct for this model
            pc = np.array([clean[stems[i]][0] for i in keep])
            pa = adv_p[keep]
            out_path = run / "confidence_drop.json"
            fresh = name == TARGETS[0]   # a run being (re)scored starts its file over
            result = json.loads(out_path.read_text()) if out_path.exists() and not fresh else {}
            result[name] = dict(n_clean_correct=len(keep), p_clean=float(pc.mean()), p_adv=float(pa.mean()),
                                acd=float((pc - pa).mean()), rcd=float(((pc - pa) / pc).mean()))
            out_path.write_text(json.dumps(result, indent=1))
        print(f"scored {name} on {len(todo)} runs", flush=True)
        del model
        torch.cuda.empty_cache()

    summary = []
    for run in runs:
        r = json.loads((run / "confidence_drop.json").read_text())
        surrogate = run.parent.name
        tr = [r[m] for m in TARGETS if m != surrogate]
        summary.append(dict(run=run.name, surrogate=surrogate, n=len(list((run / "images").glob("*_adversarial.png"))),
                            wb_acd=r[surrogate]["acd"], wb_rcd=r[surrogate]["rcd"],
                            acd=float(np.mean([t["acd"] for t in tr])), rcd=float(np.mean([t["rcd"] for t in tr])),
                            p_clean=float(np.mean([t["p_clean"] for t in tr])), p_adv=float(np.mean([t["p_adv"] for t in tr]))))
    SUMMARY.write_text(json.dumps(summary, indent=1))
    print("summary ->", SUMMARY, flush=True)


if __name__ == "__main__":
    main()
