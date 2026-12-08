"""CLIP-style vision-language models, wrapped so the LTA attack sees an ordinary classifier.

The attack loop calls ``surrogate(x) -> logits`` on a normalized image batch. A CLIP image
encoder plus a fixed matrix of text embeddings is exactly that:

    logits = logit_scale * normalize(f_img(x)) @ normalize(T).T

``ZeroShotHead``:  T = one embedding per ImageNet class (prompt-ensembled); label = class index.
``RetrievalHead``: T = every caption of the test set; the image's own captions are the positives.
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn

from models import AttackViewTransform

logger = logging.getLogger("vae_experiment.vlm")


@dataclass(frozen=True)
class Spec:
    backend: str  # "open_clip" or "fgclip"
    arch: str     # open_clip architecture, or HF repo id
    pretrained: str = ""


VLM_MODELS: dict[str, Spec] = {
    # surrogates
    "clip_b16": Spec("open_clip", "ViT-B-16", "openai"),
    "clip_b32": Spec("open_clip", "ViT-B-32", "openai"),
    # same architecture, other training data
    "laion_b16": Spec("open_clip", "ViT-B-16", "laion2b_s34b_b88k"),
    "dfn_b16": Spec("open_clip", "ViT-B-16-quickgelu", "dfn2b"),
    "metaclip_b16": Spec("open_clip", "ViT-B-16-quickgelu", "metaclip_fullcc"),
    "metaclip_l14": Spec("open_clip", "ViT-L-14-quickgelu", "metaclip_fullcc"),
    "siglip_b16": Spec("open_clip", "ViT-B-16-SigLIP", "webli"),
    "siglip2_b16": Spec("open_clip", "ViT-B-16-SigLIP2", "webli"),
    "eva02_b16": Spec("open_clip", "EVA02-B-16", "merged2b_s8b_b131k"),
    "fgclip_b16": Spec("fgclip", "qihoo360/fg-clip-base"),
    # larger ViT
    "clip_l14": Spec("open_clip", "ViT-L-14", "openai"),
    # CNN image encoders
    "clip_rn50": Spec("open_clip", "RN50", "openai"),
    "clip_rn101": Spec("open_clip", "RN101", "openai"),
    "clip_rn50x4": Spec("open_clip", "RN50x4", "openai"),
    "clip_rn50x16": Spec("open_clip", "RN50x16", "openai"),
    "convnext_b": Spec("open_clip", "convnext_base_w", "laion2b_s13b_b82k"),
}
VLM_SURROGATES = ("clip_b16", "clip_b32")
VLM_TARGETS = tuple(VLM_MODELS)


class VLM(nn.Module):
    """Uniform interface: normalized image batch -> unit image embedding; captions -> unit text embedding."""

    def __init__(self, name: str, image_size: int, mean: Sequence[float], std: Sequence[float],
                 logit_scale: float, weights: str):
        super().__init__()
        self.name, self.image_size, self.mean, self.std = name, int(image_size), tuple(mean), tuple(std)
        self.logit_scale, self.weights = float(logit_scale), weights

    @property
    def preprocessing(self) -> AttackViewTransform:
        # same view the attack feeds the surrogate: bilinear resize to the input size, no crop
        return AttackViewTransform(self.image_size, self.mean, self.std)

    def image_features(self, x: Tensor) -> Tensor:
        raise NotImplementedError

    def text_features(self, texts: list[str]) -> Tensor:
        raise NotImplementedError

    def encode_image(self, x: Tensor) -> Tensor:
        return nn.functional.normalize(self.image_features(x).float(), dim=-1)

    @torch.no_grad()
    def encode_text(self, texts: Sequence[str], batch_size: int = 256) -> Tensor:
        out = [nn.functional.normalize(self.text_features(list(texts[i:i + batch_size])).float(), dim=-1)
               for i in range(0, len(texts), batch_size)]
        return torch.cat(out)


class OpenClipVLM(VLM):
    def __init__(self, name: str, spec: Spec, device: str):
        import open_clip

        model = open_clip.create_model(spec.arch, pretrained=spec.pretrained, device=device)
        cfg = open_clip.get_model_preprocess_cfg(model)
        size = cfg["size"][0] if isinstance(cfg["size"], (tuple, list)) else cfg["size"]
        super().__init__(name, size, cfg["mean"], cfg["std"], model.logit_scale.exp().item(),
                         f"open_clip:{spec.arch}/{spec.pretrained}")
        self.model = model
        self.tokenizer = open_clip.get_tokenizer(spec.arch)
        self.device = device

    def image_features(self, x: Tensor) -> Tensor:
        return self.model.encode_image(x)

    def text_features(self, texts: list[str]) -> Tensor:
        return self.model.encode_text(self.tokenizer(texts).to(self.device))


class FGClipVLM(VLM):
    """FG-CLIP (qihoo360/fg-clip-base), short-caption path, in the stock transformers ``CLIPModel``.

    For captions of up to 77 tokens FG-CLIP is a plain CLIP ViT-B/16: ``position_embedding`` (77)
    and ``text_projection`` (its remote code with ``walk_short_pos=True``). The long-caption
    embeddings, FILIP projection and region heads are not needed, so the weights are loaded into
    ``CLIPModel`` directly; the remote code does not run under transformers 5.
    """

    UNUSED = ("position_embedding_ori", "position_embedding_res", "text_filip_projection",
              "logit_scale_finegraind", "logit_scale_hardneg")

    def __init__(self, name: str, spec: Spec, device: str):
        import json

        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        from transformers import CLIPConfig, CLIPModel, CLIPTokenizer

        config = json.loads(Path(hf_hub_download(spec.arch, "config.json")).read_text())
        model = CLIPModel(CLIPConfig(text_config=config["text_config"], vision_config=config["vision_config"],
                                     projection_dim=config["projection_dim"]))
        state = load_file(hf_hub_download(spec.arch, "model.safetensors"))
        state = {k: v for k, v in state.items() if not any(u in k for u in self.UNUSED)}
        missing, unexpected = model.load_state_dict(state, strict=False)
        missing = [k for k in missing if not k.endswith("position_ids")]
        if missing or unexpected:
            raise RuntimeError(f"FG-CLIP weights do not match CLIPModel: missing={missing} unexpected={unexpected}")
        pre = json.loads(Path(hf_hub_download(spec.arch, "preprocessor_config.json")).read_text())
        crop = pre.get("crop_size", pre.get("size"))
        size = crop["height"] if isinstance(crop, dict) else int(crop)
        super().__init__(name, size, pre["image_mean"], pre["image_std"], model.logit_scale.exp().item(),
                         f"hf:{spec.arch} (short-caption path)")
        self.model = model.to(device)
        self.tokenizer = CLIPTokenizer.from_pretrained(spec.arch)
        self.device = device

    @staticmethod
    def _projected(output) -> Tensor:
        # transformers 5 returns a ModelOutput whose pooler_output is the projected embedding; 4.x a tensor
        return output if isinstance(output, Tensor) else output.pooler_output

    def image_features(self, x: Tensor) -> Tensor:
        return self._projected(self.model.get_image_features(pixel_values=x))

    def text_features(self, texts: list[str]) -> Tensor:
        tokens = self.tokenizer(texts, max_length=77, padding="max_length", truncation=True, return_tensors="pt")
        return self._projected(self.model.get_text_features(input_ids=tokens["input_ids"].to(self.device)))


def load_vlm(name: str, device: str) -> VLM:
    if name not in VLM_MODELS:
        raise ValueError(f"Unknown VLM {name!r}; choose from {', '.join(VLM_MODELS)}")
    spec = VLM_MODELS[name]
    logger.info("Loading VLM | model=%s | %s", name, spec)
    vlm = (OpenClipVLM if spec.backend == "open_clip" else FGClipVLM)(name, spec, device)
    vlm.eval().requires_grad_(False)
    logger.info("VLM ready | model=%s | input=%d | mean=%s | std=%s | logit_scale=%.2f",
                name, vlm.image_size, vlm.mean, vlm.std, vlm.logit_scale)
    return vlm


class ZeroShotHead(nn.Module):
    """Zero-shot classifier: logits over the class text embeddings (rows of ``text_weights``)."""

    def __init__(self, vlm: VLM, text_weights: Tensor):
        super().__init__()
        self.vlm = vlm
        self.register_buffer("text_weights", nn.functional.normalize(text_weights.float(), dim=-1))

    def forward(self, x: Tensor) -> Tensor:
        return self.vlm.logit_scale * self.vlm.encode_image(x) @ self.text_weights.T


class RetrievalHead(nn.Module):
    """Image -> text retrieval as a classifier with one "true class": the image's own captions.

    Output column 0 aggregates the scores of the positive captions; the other columns are every
    other caption, so ``label = 0`` and the existing losses apply unchanged:
        margin: best other caption - best own caption          (reduce="max")
        CE:     logsumexp(all) - logsumexp(own captions)          (reduce="logsumexp")
    Call ``set_positives`` with the image's caption indices before attacking it.
    """

    def __init__(self, vlm: VLM, caption_embeddings: Tensor, reduce: str = "max"):
        super().__init__()
        if reduce not in ("max", "logsumexp"):
            raise ValueError("reduce must be 'max' or 'logsumexp'")
        self.vlm, self.reduce = vlm, reduce
        self.register_buffer("captions", nn.functional.normalize(caption_embeddings.float(), dim=-1))
        self.register_buffer("mask", torch.zeros(len(caption_embeddings), dtype=torch.bool))

    def set_positives(self, indices: Sequence[int]) -> None:
        self.mask.zero_()
        self.mask[list(indices)] = True

    def forward(self, x: Tensor) -> Tensor:
        if not self.mask.any():
            raise RuntimeError("RetrievalHead: call set_positives before the forward pass.")
        scores = self.vlm.logit_scale * self.vlm.encode_image(x) @ self.captions.T
        own = scores[:, self.mask]
        own = own.amax(dim=1) if self.reduce == "max" else own.logsumexp(dim=1)
        return torch.cat([own[:, None], scores[:, ~self.mask]], dim=1)
