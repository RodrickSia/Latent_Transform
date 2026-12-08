"""Text side of the VLM attack: zero-shot class weights and caption embeddings, cached per model."""

import logging
from pathlib import Path

import torch
from torch import Tensor, nn

import config as cfg
from vlm.models import VLM

logger = logging.getLogger("vae_experiment.vlm")
CACHE_DIR = cfg.OUTPUT_DIR / "vlm" / "text_cache"


def _cached(path: Path, build) -> Tensor:
    if path.is_file():
        return torch.load(path, map_location="cpu")
    path.parent.mkdir(parents=True, exist_ok=True)
    value = build().cpu()
    torch.save(value, path)
    logger.info("Cached text embeddings | %s | shape=%s", path, tuple(value.shape))
    return value


def zeroshot_weights(vlm: VLM) -> Tensor:
    """(1000, D) ImageNet class embeddings: mean over the 80 OpenAI prompt templates, re-normalized."""
    from open_clip.zero_shot_metadata import IMAGENET_CLASSNAMES, OPENAI_IMAGENET_TEMPLATES

    def build() -> Tensor:
        rows = []
        for name in IMAGENET_CLASSNAMES:
            embeddings = vlm.encode_text([template(name) for template in OPENAI_IMAGENET_TEMPLATES])
            rows.append(nn.functional.normalize(embeddings.mean(dim=0), dim=-1))
        return torch.stack(rows)

    return _cached(CACHE_DIR / f"{vlm.name}_imagenet.pt", build)


def caption_embeddings(vlm: VLM, dataset: str, captions: list[str]) -> Tensor:
    """(num_captions, D) unit embeddings of every caption, in dataset order."""
    path = CACHE_DIR / f"{vlm.name}_{dataset}_captions.pt"
    value = _cached(path, lambda: vlm.encode_text(captions))
    if len(value) != len(captions):  # stale cache from another dataset version
        path.unlink()
        value = _cached(path, lambda: vlm.encode_text(captions))
    return value
