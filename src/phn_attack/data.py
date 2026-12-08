from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class LabelledImages(Dataset):
    """``<index>_label<class>.png`` files, resized and scaled to [-1, 1] (VAE input)."""

    def __init__(self, directory: Path, size: tuple[int, int], limit: int | None = None):
        self.paths = sorted(p for p in Path(directory).glob("*_label*.png") if p.is_file())
        if limit is not None:
            self.paths = self.paths[:limit]
        if not self.paths:
            raise FileNotFoundError(f"No *_label*.png images in {directory}")
        self.labels = []
        for path in self.paths:
            label = int(path.stem.rsplit("_label", 1)[1])
            if not 0 <= label < 1000:
                raise ValueError(f"Invalid ImageNet-1K class ID in {path.name}")
            self.labels.append(label)
        self.size = size

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        with Image.open(self.paths[index]) as source:
            image = source.convert("RGB").resize(self.size)
        array = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
        return torch.from_numpy(array).permute(2, 0, 1), self.labels[index]
