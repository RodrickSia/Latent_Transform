"""Batched version of main.evaluate_target: same CSV columns, same metrics.

Images are loaded and preprocessed by DataLoader workers and classified in
batches on the GPU. Clean predictions are computed once per target with
``clean_predictions`` and reused for every adversarial folder scored with it.
"""

import csv
import logging
from collections.abc import Callable
from pathlib import Path

import torch
from PIL import Image
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

import config as cfg
from vae.main import calculate_metrics

logger = logging.getLogger("vae_experiment")


class _Images(Dataset):
    def __init__(self, paths: list[Path], preprocessing: Callable, resize: bool):
        self.paths, self.preprocessing, self.resize = paths, preprocessing, resize

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> Tensor:
        with Image.open(self.paths[index]) as source:
            image = source.convert("RGB")
            if self.resize:
                image = image.resize((cfg.W, cfg.H))
        return self.preprocessing(image)


@torch.inference_mode()
def predict(model: nn.Module, preprocessing: Callable, paths: list[Path], device: str,
            resize: bool = False, batch_size: int = 64, workers: int = 8) -> list[int]:
    loader = DataLoader(_Images(paths, preprocessing, resize), batch_size=batch_size,
                        num_workers=workers, pin_memory=str(device).startswith("cuda"))
    predictions: list[int] = []
    for batch in loader:
        logits = model(batch.to(device, non_blocking=True))
        if not torch.isfinite(logits).all().item():
            raise FloatingPointError("Non-finite target logits.")
        predictions += logits.argmax(dim=1).tolist()
    return predictions


def clean_predictions(model, preprocessing, samples: list[tuple[Path, int]], device: str, **kw) -> list[int]:
    """Clean images are resized to cfg.W x cfg.H first, exactly like main.evaluate_target."""
    return predict(model, preprocessing, [path for path, _ in samples], device, resize=True, **kw)


def evaluate_target(model, preprocessing, samples: list[tuple[Path, int]], image_dir: Path,
                    prediction_path: Path, device: str, clean: list[int], **kw) -> dict:
    """Score ``image_dir/<stem>_adversarial.png`` against precomputed clean predictions."""
    paths = [image_dir / f"{path.stem}_adversarial.png" for path, _ in samples]
    adversarial = predict(model, preprocessing, paths, device, **kw)
    clean_correct = adversarial_correct = successful = 0
    with prediction_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("image", "label", "clean_prediction", "adversarial_prediction",
                         "attack_success", "success_on_clean_correct"))
        for (path, label), clean_prediction, adversarial_prediction in zip(samples, clean, adversarial):
            was_correct = clean_prediction == label
            is_correct = adversarial_prediction == label
            attack_success = was_correct and not is_correct
            clean_correct += int(was_correct)
            adversarial_correct += int(is_correct)
            successful += int(attack_success)
            writer.writerow((path.name, label, clean_prediction, adversarial_prediction,
                             not is_correct, attack_success))
    logger.info("Scored | %s | %d images", prediction_path, len(samples))
    return calculate_metrics(len(samples), clean_correct, adversarial_correct, successful)
