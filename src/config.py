from pathlib import Path


DEVICE = "cuda"
VAE_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
IMAGENET_DIR = Path(__file__).resolve().parents[1] / "data" / "imagenet_eval"
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs"
TRAIN_DIR = Path(__file__).resolve().parents[1] / "data" / "imagenet_train"  # PHN training images, disjoint from IMAGENET_DIR
LOG_INTERVAL = 10

T = 150  # adversarial optimization steps
K = 4  # sampled perturbations per EOT loss
N = 10  # smoothing interval (steps)
EPSILON = 16 / 255
LAMBDA = 10.0  # soft penalty weight
LR = 0.1
SEED = 42

H = 256
W = 256
CROP_SIZE = 224

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

SMOOTH_KERNEL_SIZE = 3  # must be odd
SMOOTH_SIGMA = 0.5

OBJECTIVE = "margin"  # surrogate objective: "margin" (CW) or "ce" (paper)
KAPPA = 9999.0  # margin confidence; only used when OBJECTIVE == "margin". Was 0.0, which stops the gradient as soon as the surrogate is fooled
PENALTY_NORM = "l2"  # "l2", "l1", "paper" (epsilon hinge), or "none"

# VLM attack (src/vlm): image-text retrieval test sets, written by src/download_retrieval_eval.py
DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def retrieval_dir(name: str) -> Path:
    """data/<name>_test, e.g. data/flickr30k_test; flickr30k_full -> data/flickr30k (all 31014 images)."""
    return DATA_DIR / "flickr30k" if name == "flickr30k_full" else DATA_DIR / f"{name}_test"
