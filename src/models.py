import logging
from collections.abc import Callable, Sequence

import numpy as np
import torch
from PIL import Image
from torch import Tensor, nn
from torchvision.models import get_model, get_model_weights


SURROGATES = (
    "resnet50", "resnet152", "vgg16", "mobilenet_v2", "inception_v3",
    "vit_b_16", "pit_b", "visformer_small", "swin_t",
)
TARGETS = (
    "resnet50", "resnet152", "vgg16", "mobilenet_v2", "inception_v3",
    "vit_b_16", "pit_b", "visformer_small", "swin_t",
)
logger = logging.getLogger("vae_experiment.models")


class AttackViewTransform:
    """Evaluation preprocessing that matches what the attack feeds the surrogate.

    The attack resizes the 256x256 image straight to the classifier's input size with
    bilinear interpolation (no antialias, no center crop) and normalizes it. Evaluation
    used each model's own weights transform instead (resize with antialias, then center
    crop), so the surrogate was scored on a different view than it was attacked on.
    Accepts a PIL image or a [0, 1] tensor (CHW or NCHW); returns the same layout.
    """

    def __init__(self, size: int, mean: Sequence[float], std: Sequence[float]):
        self.size, self.mean, self.std = int(size), tuple(mean), tuple(std)

    def __call__(self, image: Image.Image | Tensor) -> Tensor:
        if isinstance(image, Image.Image):
            image = torch.from_numpy(np.asarray(image.convert("RGB"), dtype=np.float32) / 255).permute(2, 0, 1)
        unbatched = image.ndim == 3
        batch = (image.unsqueeze(0) if unbatched else image).float()
        batch = nn.functional.interpolate(batch, size=(self.size, self.size), mode="bilinear", align_corners=False)
        mean = torch.tensor(self.mean, device=batch.device).view(1, 3, 1, 1)
        std = torch.tensor(self.std, device=batch.device).view(1, 3, 1, 1)
        batch = (batch - mean) / std
        return batch.squeeze(0) if unbatched else batch

    def __repr__(self) -> str:
        return (f"AttackViewTransform(size={self.size}, bilinear, no antialias, no crop, "
                f"mean={self.mean}, std={self.std})")


def load_classifier(
    name: str, device: str
) -> tuple[nn.Module, Callable[[Image.Image], Tensor], str]:
    """Load a paper architecture and its evaluation preprocessing (attack-matched view, see AttackViewTransform)."""
    if name not in TARGETS:
        raise ValueError(f"Unsupported classifier: {name}")
    logger.info("Loading classifier | model=%s | device=%s", name, device)
    if name in ("pit_b", "visformer_small"):
        import timm
        from timm.data import resolve_model_data_config

        model_name = "pit_b_224" if name == "pit_b" else name
        model = timm.create_model(model_name, pretrained=True)
        data = resolve_model_data_config(model)
        preprocessing = AttackViewTransform(data["input_size"][-1], data["mean"], data["std"])
        weights_name = model.pretrained_cfg["hf_hub_id"]
    else:
        weights = get_model_weights(name).DEFAULT
        model = get_model(name, weights=weights)
        reference = weights.transforms()
        preprocessing = AttackViewTransform(reference.crop_size[0], reference.mean, reference.std)
        weights_name = str(weights)
    model.to(device).eval().requires_grad_(False)
    logger.info("Classifier ready | model=%s | weights=%s", name, weights_name)
    return model, preprocessing, weights_name
