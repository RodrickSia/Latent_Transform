"""Web demo: attack one evaluation image with the latent attack and show the result.

Two settings, both ResNet-50 surrogate, CW margin loss (kappa 9999), Adam lr 0.1, latent smoothing every 10 steps:
  * default: OPS 5x4 (beta 2) + L2 penalty x 0.1, in-loop eps 16/255 soft (tanh) clip, as the run
    resnet50_margin_kappa9999_l2w0.1_linf16_ops5x4_T300 (that run used 300 steps; the demo defaults to 150);
  * no eps cap: no penalty, EOT k=4, as the run resnet50_margin_kappa9999_none_pixel.
The adversarial image is scored on the 9 evaluation models with the attack-matched preprocessing.

Usage (from the repo root):
    PYTHONPATH=src uv run --with gradio python -m demo.app [--port 7860] [--share-user demo]
No login by default; set DEMO_PASSWORD to require user "demo" (or --user) and that password.
"""

import argparse
import os
import secrets
import threading
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.models import ResNet50_Weights

import config as cfg
from models import TARGETS, load_classifier
from vae.autoencoder import load_vae
from vae.generate_adversarial_image import generate_adversarial_image

CATEGORIES = ResNet50_Weights.DEFAULT.meta["categories"]
SURROGATE = "resnet50"
SHORT = {"resnet50": "ResNet-50 (surrogate)", "resnet152": "ResNet-152", "vgg16": "VGG-16",
         "mobilenet_v2": "MobileNet-v2", "inception_v3": "Inception-v3", "vit_b_16": "ViT-B/16",
         "pit_b": "PiT-B", "visformer_small": "Visformer-S", "swin_t": "Swin-T"}
BASE = dict(
    k=cfg.K, epsilon=cfg.EPSILON, learning_rate=cfg.LR,
    smoothing_interval=cfg.N, kernel_size=cfg.SMOOTH_KERNEL_SIZE, sigma=cfg.SMOOTH_SIGMA,
    width=cfg.W, height=cfg.H, crop_size=cfg.CROP_SIZE, mean=cfg.IMAGENET_MEAN, std=cfg.IMAGENET_STD,
    objective="margin", kappa=9999.0, latent_mode=False, lr_schedule=False, log_interval=cfg.LOG_INTERVAL,
)
OPS_L2 = "OPS 5×4 + L2 × 0.1, ε 16/255 soft clip"
UNCAPPED = "No ε cap, no penalty"
SETTINGS = {
    OPS_L2: dict(BASE, penalty_norm="l2", penalty_weight=0.1, linf_eps=16 / 255, bound="soft",
                 ops_neighbors=5, ops_operators=4, ops_beta=2.0),
    UNCAPPED: dict(BASE, penalty_norm="none", penalty_weight=cfg.LAMBDA, linf_eps=None),
}
DIFF_SCALE = {OPS_L2: 16, UNCAPPED: 64}  # |delta| shown with white = this many /255


def list_images() -> list[tuple[str, Path, int]]:
    out = []
    for path in sorted(cfg.IMAGENET_DIR.glob("*_label*.png")):
        label = int(path.stem.rsplit("_label", 1)[1])
        out.append((f"{path.stem} · {CATEGORIES[label]}", path, label))
    return out


class Demo:
    def __init__(self, device: str):
        self.device = device
        self.vae = load_vae(device)
        self.models = {name: load_classifier(name, device)[:2] for name in TARGETS}
        self.lock = threading.Lock()  # one attack at a time on the GPU

    @torch.inference_mode()
    def predict(self, image: Image.Image, label: int) -> dict[str, tuple[int, float, float]]:
        """Per model: (predicted class, its probability, probability of ``label``)."""
        out = {}
        for name, (model, pre) in self.models.items():
            probs = model(pre(image)[None].to(self.device)).softmax(1)[0]
            top = int(probs.argmax())
            out[name] = (top, float(probs[top]), float(probs[label]))
        return out

    def attack(self, source: Image.Image, label: int, setting: str, steps: int, seed: int) -> Image.Image:
        with self.lock:
            torch.manual_seed(int(seed))
            surrogate = self.models[SURROGATE][0]
            return generate_adversarial_image(self.vae, surrogate, source, label, steps=int(steps),
                                              **SETTINGS[setting])


def diff_map(clean: Image.Image, adversarial: Image.Image, scale: int) -> tuple[Image.Image, dict]:
    c = np.asarray(clean, np.float32)
    a = np.asarray(adversarial, np.float32)
    d = np.abs(a - c)
    mse = float(np.mean((a - c) ** 2))
    stats = dict(psnr=10 * np.log10(255 ** 2 / max(mse, 1e-12)), mean=float(d.mean()), max=float(d.max()))
    img = Image.fromarray(np.clip(d.mean(2) / scale * 255, 0, 255).astype(np.uint8))
    return img, stats


def build_ui(demo: "Demo"):
    import gradio as gr

    images = list_images()
    by_name = {name: (path, label) for name, path, label in images}
    class_names = [f"{i} · {c}" for i, c in enumerate(CATEGORIES)]  # index keeps duplicate names apart

    def show_clean(name):
        path, _ = by_name[name]
        return Image.open(path).convert("RGB").resize((cfg.W, cfg.H))

    def pick_random():
        return gr.update(value=images[secrets.randbelow(len(images))][0])

    def attack_and_score(source: Image.Image, label: int, setting, steps, seed):
        clean = source.convert("RGB").resize((cfg.W, cfg.H))
        adversarial = demo.attack(source, label, setting, steps, seed).convert("RGB")
        scale = DIFF_SCALE[setting]
        diff, st = diff_map(clean, adversarial, scale)
        before, after = demo.predict(clean, label), demo.predict(adversarial, label)
        rows, fooled = [], 0
        for m in TARGETS:
            (pc, conf_c, true_c), (pa, conf_a, true_a) = before[m], after[m]
            wrong = pa != label
            if m != SURROGATE and wrong:
                fooled += 1
            rows.append([SHORT[m], CATEGORIES[label], CATEGORIES[pc], CATEGORIES[pa]])
        summary = (f"**True class:** {CATEGORIES[label]}  \n"
                   f"**PSNR** {st['psnr']:.1f} dB · **mean |δ|** {st['mean']:.1f}/255 · **max |δ|** {st['max']:.0f}/255  \n"
                   f"**Transfer models fooled:** {fooled}/8  \n*Setting:* {setting}, {int(steps)} steps")
        return (clean, adversarial, gr.update(value=diff, label=f"|adversarial − clean| (white = {scale}/255)"),
                summary, rows)

    def run_set(name, setting, steps, seed, progress=gr.Progress(track_tqdm=True)):
        path, label = by_name[name]
        with Image.open(path) as source:
            return attack_and_score(source.convert("RGB"), label, setting, steps, seed)

    def run_upload(image, class_name, setting, steps, seed, progress=gr.Progress(track_tqdm=True)):
        if image is None:
            raise gr.Error("Upload an image first.")
        if not class_name:
            raise gr.Error("Choose the image's true class.")
        return attack_and_score(image, int(class_name.split(" · ", 1)[0]), setting, steps, seed)

    with gr.Blocks(title="Latent Transform Attack demo") as ui:
        gr.Markdown(
            "## Latent Transform Attack demo\n"
            "Attack an image through the Stable Diffusion 1.5 VAE latent: pick one of the 1,000 ImageNet validation "
            "images, or upload your own and choose its true class. "
            "Both settings: ResNet-50 surrogate, CW margin loss (κ = 9999), Adam lr 0.1, latent smoothing every "
            "10 steps.  \n**Default — OPS 5×4 + L2 × 0.1, ε 16/255 soft clip:** the gradient is averaged over the "
            "image and 20 noised, transformed copies; an L2 penalty (weight 0.1) keeps the change small; every pixel "
            "stays within 16/255 (about 15 s at 150 steps).  \n**No ε cap, no penalty:** gradient averaged over "
            "4 random resize-crops; pixels can change without limit (about 10 s at 150 steps).  \n"
            "Images are resized to 256 × 256. The result is classified by 9 models; the 8 other than ResNet-50 "
            "never see the attack.")
        with gr.Row():
            with gr.Column(scale=2):
                with gr.Tabs():
                    with gr.Tab("ImageNet validation set"):
                        choice = gr.Dropdown([n for n, _, _ in images], value=images[0][0],
                                             label="Image (1,000 ImageNet val)")
                        with gr.Row():
                            rnd = gr.Button("Random image")
                            go = gr.Button("Run attack", variant="primary")
                    with gr.Tab("Upload your own"):
                        upload = gr.Image(label="Your image", type="pil", sources=["upload", "clipboard"], height=256)
                        cls = gr.Dropdown(class_names, value=None, label="True class (type to search, 1,000 ImageNet classes)")
                        go_up = gr.Button("Run attack on upload", variant="primary")
                setting = gr.Radio([OPS_L2, UNCAPPED], value=OPS_L2, label="Attack setting")
                steps = gr.Slider(10, 300, value=cfg.T, step=10, label="Steps (150 = experiment setting)")
                seed = gr.Number(value=cfg.SEED, precision=0, label="Seed")
            summary = gr.Markdown()
        with gr.Row():
            clean = gr.Image(label="Clean (256 × 256)", type="pil", value=show_clean(images[0][0]))
            adv = gr.Image(label="Adversarial", type="pil")
            diff = gr.Image(label=f"|adversarial − clean| (white = {DIFF_SCALE[OPS_L2]}/255)", type="pil")
        table = gr.Dataframe(
            headers=["Model", "Correct label", "Clean label", "Adversarial label"],
            label="Predicted label of each model")
        outputs = [clean, adv, diff, summary, table]
        choice.change(show_clean, choice, clean)
        rnd.click(pick_random, None, choice)
        go.click(run_set, [choice, setting, steps, seed], outputs, concurrency_limit=1, concurrency_id="gpu")
        go_up.click(run_upload, [upload, cls, setting, steps, seed], outputs, concurrency_limit=1,
                    concurrency_id="gpu")
    return ui


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--user", default="demo")
    ap.add_argument("--device", default=cfg.DEVICE)
    args = ap.parse_args()
    password = os.environ.get("DEMO_PASSWORD")
    auth = (args.user, password) if password else None
    ui = build_ui(Demo(args.device))
    ui.queue(max_size=8).launch(server_name="127.0.0.1", server_port=args.port, auth=auth, max_file_size="10mb")


if __name__ == "__main__":
    main()
