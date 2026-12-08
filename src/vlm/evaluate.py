"""Score a VLM attack run on target vision-language models.

    uv run python -m vlm.evaluate --run-dir outputs/vlm/zeroshot_imagenet/clip_b16/<run> [--targets all]

zeroshot (ImageNet): each target classifies with its own prompt-ensembled class embeddings;
    same CSV columns and metrics as the CNN experiments (asr_pct, clean_correct_asr_pct, ...).
retrieval (Flickr30k / COCO), protocol of Co-Attack / SGA (attacked images, clean captions):
    TR@K: an image query is correct if one of its captions is in the top K of all captions.
    IR@K: a caption query is correct if its image is in the top K of all images; the gallery is
          all clean images (clean) or all adversarial images (adversarial).
    asr: among queries correct at R@1 on clean images, the share that is wrong on adversarial ones.
"""

import argparse
import csv
import json
import logging
from collections.abc import Sequence
from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import DataLoader

import config as cfg
from batch_eval import _Images, clean_predictions, evaluate_target
from vae.main import write_json
from vlm.data import EvalSet, load_eval_set
from vlm.models import VLM, VLM_TARGETS, ZeroShotHead, load_vlm
from vlm.text import caption_embeddings, zeroshot_weights

logger = logging.getLogger("vae_experiment")
KS = (1, 5, 10)


def adversarial_paths(eval_set: EvalSet, image_dir: Path) -> list[Path]:
    return [image_dir / f"{s.path.stem}_adversarial.png" for s in eval_set.samples]


@torch.inference_mode()
def embed_images(vlm: VLM, paths: list[Path], device: str, resize: bool,
                 batch_size: int = 64, workers: int = 8) -> Tensor:
    loader = DataLoader(_Images(paths, vlm.preprocessing, resize), batch_size=batch_size,
                        num_workers=workers, pin_memory=str(device).startswith("cuda"))
    return torch.cat([vlm.encode_image(batch.to(device, non_blocking=True)) for batch in loader])


def recall(images: Tensor, captions: Tensor, owner: Tensor, chunk: int = 4096) -> dict[str, Tensor]:
    """Per-query top-K hits. ``owner[j]`` = index of the image caption j belongs to.

    Scores are computed in chunks of ``chunk`` queries, so the full (images x captions) matrix
    is never held at once (Flickr30k full: 31k x 155k).
    """
    k_tr, k_ir = min(max(KS), len(captions)), min(max(KS), len(images))
    tr_top = torch.cat([(images[i:i + chunk] @ captions.T).topk(k_tr, dim=1).indices
                        for i in range(0, len(images), chunk)])            # captions ranked per image
    ir_top = torch.cat([(captions[j:j + chunk] @ images.T).topk(k_ir, dim=1).indices
                        for j in range(0, len(captions), chunk)])          # images ranked per caption
    tr_hit = owner[tr_top] == torch.arange(len(images), device=images.device)[:, None]
    ir_hit = ir_top == owner[:, None]
    hits = {}
    for kk in KS:
        hits[f"tr@{kk}"] = tr_hit[:, :kk].any(dim=1)
        hits[f"ir@{kk}"] = ir_hit[:, :kk].any(dim=1)
    return hits


def retrieval_metrics(clean: dict[str, Tensor], adversarial: dict[str, Tensor]) -> dict:
    out = {}
    for task in ("tr", "ir"):
        for kk in KS:
            key = f"{task}@{kk}"
            out[f"{key}_clean_pct"] = 100 * clean[key].float().mean().item()
            out[f"{key}_adversarial_pct"] = 100 * adversarial[key].float().mean().item()
            out[f"{key}_drop_pct"] = out[f"{key}_clean_pct"] - out[f"{key}_adversarial_pct"]
        correct = clean[f"{task}@1"]
        fooled = correct & ~adversarial[f"{task}@1"]
        out[f"{task}_queries"] = len(correct)
        out[f"{task}_asr_pct"] = 100 * fooled.sum().item() / correct.sum().item() if correct.any() else None
    return out


def evaluate_retrieval(vlm: VLM, eval_set: EvalSet, image_dir: Path, run_dir: Path, device: str, **kw) -> dict:
    captions = caption_embeddings(vlm, eval_set.name, eval_set.captions).to(device)
    owner = torch.tensor([s.label for s in eval_set.samples for _ in s.captions], device=device)
    clean = recall(embed_images(vlm, [s.path for s in eval_set.samples], device, True, **kw), captions, owner)
    adversarial = recall(embed_images(vlm, adversarial_paths(eval_set, image_dir), device, False, **kw),
                         captions, owner)
    # per image: TR@1 and how many of its captions find it at IR@1
    with (run_dir / f"{vlm.name}_retrieval.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("image", "tr1_clean", "tr1_adversarial", "ir1_clean_hits", "ir1_adversarial_hits"))
        for i, sample in enumerate(eval_set.samples):
            ids = list(sample.captions)
            writer.writerow((sample.path.name, bool(clean["tr@1"][i]), bool(adversarial["tr@1"][i]),
                             int(clean["ir@1"][ids].sum()), int(adversarial["ir@1"][ids].sum())))
    return retrieval_metrics(clean, adversarial)


def evaluate_zeroshot(vlm: VLM, eval_set: EvalSet, image_dir: Path, run_dir: Path, device: str, **kw) -> dict:
    head = ZeroShotHead(vlm, zeroshot_weights(vlm)).to(device)
    samples = [(s.path, s.label) for s in eval_set.samples]
    clean = clean_predictions(head, vlm.preprocessing, samples, device, **kw)
    return evaluate_target(head, vlm.preprocessing, samples, image_dir,
                           run_dir / f"{vlm.name}_predictions.csv", device, clean, **kw)


def evaluate_run(run_dir: Path, eval_set: EvalSet, targets: Sequence[str], device: str, **kw) -> dict:
    results_path = run_dir / "results.json"
    results = json.loads(results_path.read_text()) if results_path.is_file() else {}
    score = evaluate_zeroshot if eval_set.task == "zeroshot" else evaluate_retrieval
    for name in targets:
        vlm = load_vlm(name, device)
        metrics = score(vlm, eval_set, run_dir / "images", run_dir, device, **kw)
        results[name] = {"weights": vlm.weights, "preprocessing": repr(vlm.preprocessing), **metrics}
        write_json(results_path, results)
        logger.info("Target results | model=%s | %s", name, metrics)
        del vlm
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
    return results


def print_table(results: dict, task: str) -> None:
    if task == "zeroshot":
        print(f"\n{'target':<14} {'clean acc':>9} {'ASR':>7} {'ASR | clean correct':>20}")
        for name, r in results.items():
            print(f"{name:<14} {r['clean_accuracy_pct']:9.1f} {r['asr_pct']:7.1f} "
                  f"{(r['clean_correct_asr_pct'] or 0):20.1f}")
    else:
        print(f"\n{'target':<14} {'TR@1 clean':>10} {'TR@1 adv':>9} {'TR ASR':>7} {'IR@1 clean':>10} "
              f"{'IR@1 adv':>9} {'IR ASR':>7}")
        for name, r in results.items():
            print(f"{name:<14} {r['tr@1_clean_pct']:10.1f} {r['tr@1_adversarial_pct']:9.1f} "
                  f"{(r['tr_asr_pct'] or 0):7.1f} {r['ir@1_clean_pct']:10.1f} "
                  f"{r['ir@1_adversarial_pct']:9.1f} {(r['ir_asr_pct'] or 0):7.1f}")


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--targets", nargs="+", default=["all"], help=f"'all' or any of: {' '.join(VLM_TARGETS)}")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", default=cfg.DEVICE)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    run = json.loads((args.run_dir / "run.json").read_text())
    eval_set = load_eval_set(run["dataset"], run.get("limit"))
    targets = list(VLM_TARGETS) if args.targets == ["all"] else args.targets
    results = evaluate_run(args.run_dir, eval_set, targets, args.device,
                           batch_size=args.batch_size, workers=args.workers)
    print_table(results, eval_set.task)


if __name__ == "__main__":
    main()
