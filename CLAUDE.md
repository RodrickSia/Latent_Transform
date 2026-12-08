# CLAUDE.md

Research code for **LTA, a latent transform adversarial attack** (arXiv 2603.06311): encode an image with a
Stable Diffusion VAE (SD-1.5 by default, selectable with `--vae`), optimize the latent against a surrogate
classifier with EOT + periodic latent smoothing, decode, and measure transfer to other models. Untargeted throughout.

For running, smoke-testing or debugging the attack, use the project skill
**`.claude/skills/run-latent-transform/`** (`SKILL.md` + `driver.py`). Don't start a full 1000-image run to
verify a change (≈10 s/image, ≈3 h); use the driver.

## Environment

- uv-managed `.venv`, Python 3.11, torch 2.14 (CUDA), single RTX 2080 Ti (11 GB).
- Always run with `PYTHONPATH=src` (modules import as `config`, `models`, `vae.*`, `vlm.*`).
- Set `HF_HUB_OFFLINE=1`; weights are cached in `~/.cache/huggingface` and `~/.cache/torch/hub`
  (includes the gated `stabilityai/stable-diffusion-3.5-medium` VAE; licence accepted on the HF account).
- One GPU job at a time: the user wants long runs sequential, not in parallel. For a short side job, pause the
  running job with `kill -STOP <pid>` and `kill -CONT` it afterwards (see `outputs/_scratch/vae_compare.sh`).
- Data (git-ignored): `data/imagenet_eval/` (1000 PNGs, `<idx>_label<cls>.png`), `data/imagenet_train/`
  (PHN training, disjoint), `data/flickr30k_test/`, `data/coco_test/`.
- Outputs (git-ignored): `outputs/<surrogate>/<run-name>/`, `outputs/vlm/<task>_<dataset>/<surrogate>/<run>/`.

## Layout

| Path | What |
|---|---|
| `src/config.py` | Attack hyperparameters as **module globals** (T=150, K=4, N=10, EPSILON=16/255, LAMBDA=10, LR=0.1, OBJECTIVE=margin, KAPPA=9999, PENALTY_NORM=l2). Read at call time, so tests/driver can patch them. |
| `src/models.py` | `SURROGATES`, `TARGETS`, `load_classifier` (torchvision; PiT-B and Visformer-S from timm). |
| `src/vae/` | Core attack. `main.py` (CLI: generate → save PNGs → evaluate), `generate_adversarial_image.py`, `loss.py`, `autoencoder.py` (VAE load), `ops.py` (OPS gradient averaging), `bpa.py` (BPA backward for ResNet), `eps_clip_eval.py`, `decode_delta.py`, `utils.py`. |
| `src/main.py` | Forwarder to `vae.main` for old `python src/main.py` commands. |
| `src/vlm/` | Same attack on CLIP-style surrogates: zero-shot ImageNet and Flickr30k/COCO retrieval. |
| `src/phn_attack/` | Pareto hypernetwork attack (attack vs. penalty trade-off front). |
| `src/explainability/` | Saliency / insertion-deletion / mask-IoU evaluation. |
| `src/demo/app.py` | Web demo for one image. |
| `src/analyze_run.py`, `compare_runs.py`, `analyze_all_runs.py`, `batch_eval.py`, `confidence_drop.py`, `wandb_*.py` | Reporting / re-evaluation. |
| `run_*.sh` | Experiment launchers (one per configuration). `run_vlm_ops15x15_clip.sh` runs the CLIP surrogates one after the other. |
| `research_notes/`, `reports/` | Literature notes (Markdown). |

## Commands

```bash
# Tests: tiny fake models, ~1 s, no downloads (74 tests, all pass)
PYTHONPATH=src uv run python -m unittest discover -s tests -v

# Real ImageNet run
uv run python -m vae.main --surrogate resnet50 --transfer-model all --run-name <name> --resume

# VLM run
uv run python -m vlm.main --task zeroshot --surrogate clip_b16 --targets all --run-name <name>
```

Key `vae.main` flags: `--surrogate --transfer-model (required) --run-name (required) --limit --objective {margin,ce}
--kappa --penalty-norm {l2,l1,paper,none} --penalty-weight --steps --latent-mode --lr-schedule --linf-eps --bound
--ops-neighbors --ops-operators --ops-beta --ops-batch-size --backward/--bpa-temperature --early-stop-margin
--vae <hf repo> --resume`.

Named configurations (as used in the reports):
- **Margin ε16**: `--objective margin --kappa 9999 --penalty-norm none --linf-eps 16 --bound hard`.
- **LTA paper baseline**: `--objective ce --penalty-norm paper --penalty-weight 10 --lr-schedule`, no `--linf-eps`.
- **Best ImageNet run so far**: margin ε16 + `--ops-neighbors 15 --ops-operators 15` (`resnet50_margin_kappa9999_none_linf16_ops15x15_clip`).

## Metrics

- ASR = share of adversarial images a model misclassifies; avg. transfer = mean over non-surrogate models.
- ACD / RCD (`src/confidence_drop.py`, `src/vlm/confidence_drop.py`): absolute / relative drop of the true-class
  probability over each model's clean-correct images.
- HM, HM-ACD, HM-RCD (the user's headline metrics): harmonic mean of SSIM with transfer/100, ACD or RCD,
  e.g. HM-RCD = 2·RCD·SSIM / (RCD + SSIM). They trade attack strength against image quality equally;
  uncapped baselines (no `--linf-eps`) change the image far more, so compare at matched budgets.

## Gotchas

- Reusing a `--run-name` without `--resume` raises `FileExistsError`; with `--resume`, existing PNGs are
  **skipped**, so use a new run name after changing attack code.
- Epsilon is a **soft penalty** unless `--linf-eps` is given; `linf_255` of 100–190 and PSNR ≈23–26 dB are normal.
- With margin objective and small kappa the margin hits 0 early and only the penalty drives the loss
  (hence default KAPPA=9999).
- `analyze_all_runs.py` scans every `run.json` under `outputs/`, including `outputs/_driver/`.
- `run_*.sh` call `uv run` or bare `python` (the latter needs `.venv` activated).

## Findings worth remembering

- SD3.5 VAE (16-channel latent) vs SD-1.5 (4-channel), margin ε16, first 10 images: transfer 41 → 68%,
  SSIM 0.854 → 0.742, HM 0.556 → 0.707. With SD-1.5 only ~47% of pixels reach the ε limit (81% with SD3.5);
  the uncapped paper baseline's δ is mostly SD-1.5 reconstruction error. Only 10 images so far: confirm on more.
- On CLIP zero-shot, the uncapped LTA baseline (`ce_paper_pixel`) beats margin ε16 on HM-RCD (0.72 vs 0.63)
  because it changes the image ~12× more in L∞; OPS 15×15 on CLIP is running to close the gap.

## Scope decisions

- VLM extension: CLIP surrogates/targets for zero-shot + retrieval, margin/CE losses only (no embedding-space loss).
- Current branch `ops-perturbation`: OPS-style gradient averaging (`src/vae/ops.py`) and related runs.
