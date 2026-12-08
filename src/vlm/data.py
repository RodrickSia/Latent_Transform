"""Evaluation sets of the VLM attack.

zeroshot:  data/imagenet_eval/<stem>_label<k>.png (the 1000 images of the CNN experiments)
retrieval: data/<dataset>_test/{images/<stem>.png, captions.json} (src/download_retrieval_eval.py)
"""

import json
from dataclasses import dataclass
from pathlib import Path

import config as cfg


@dataclass
class Sample:
    path: Path
    label: int                 # zeroshot: ImageNet class; retrieval: index of the image
    captions: tuple[int, ...]  # retrieval: indices into RetrievalSet.captions; zeroshot: ()


@dataclass
class EvalSet:
    name: str
    task: str                  # "zeroshot" or "retrieval"
    samples: list[Sample]
    captions: list[str]        # retrieval only: every caption, image after image


def imagenet(data_dir: Path = cfg.IMAGENET_DIR, limit: int | None = None) -> EvalSet:
    paths = sorted(p for p in data_dir.glob("*_label*.png") if p.is_file())
    if not paths:
        raise FileNotFoundError(f"No ImageNet images in {data_dir}")
    samples = [Sample(p, int(p.stem.rsplit("_label", 1)[1]), ()) for p in paths[:limit]]
    return EvalSet("imagenet", "zeroshot", samples, [])


def retrieval(name: str, limit: int | None = None) -> EvalSet:
    """``limit`` keeps the first N images and only their captions (a smaller gallery)."""
    root = cfg.retrieval_dir(name)
    index = root / "captions.json"
    if not index.is_file():
        raise FileNotFoundError(f"{index} missing; run: uv run python src/download_retrieval_eval.py --dataset {name}")
    samples, captions = [], []
    for i, entry in enumerate(json.loads(index.read_text(encoding="utf-8"))[:limit]):
        start = len(captions)
        captions.extend(entry["captions"])
        samples.append(Sample(root / "images" / entry["image"], i, tuple(range(start, len(captions)))))
    return EvalSet(name, "retrieval", samples, captions)


def load_eval_set(dataset: str, limit: int | None = None) -> EvalSet:
    return imagenet(limit=limit) if dataset == "imagenet" else retrieval(dataset, limit)
