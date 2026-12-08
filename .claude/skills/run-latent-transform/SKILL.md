---
name: run-latent-transform
description: Run, smoke-test, debug or screenshot the LTA latent-transform adversarial attack (SD-1.5 VAE + ImageNet surrogate). Use to run the attack on one image, run a fast end-to-end main.py experiment, generate a run report PDF, or run the unit tests after changing src/vae/ (generate_adversarial_image.py, loss.py, main.py, autoencoder.py) or the run_*.sh scripts.
---

# Run the LTA (latent transform attack) experiment

A research CLI with no server or GUI. `src/vae/main.py` (`python -m vae.main`) encodes ImageNet images with the
Stable Diffusion 1.5 VAE, optimizes the latent against a surrogate classifier
(default ResNet-50), saves adversarial PNGs, then evaluates transfer models.
To drive it, use **`.claude/skills/run-latent-transform/driver.py`**. It has two modes:

- `attack` calls `generate_adversarial_image` directly on **one** real image with the
  real VAE and surrogate. It prints the surrogate's clean and adversarial predictions plus
  Linf/L1/PSNR, then writes a `clean | adversarial | 10x diff` panel PNG. Use this for
  PRs that touch the attack, the loss or smoothing (most recent PRs do).
- `run` runs the full `main.main()` pipeline on N images with a smaller `cfg.T` and
  prints `results.json`. Use this for PRs that touch `main.py`, `models.py`, the output
  format or the run scripts.

All paths below are relative to the repo root (`Latent_Transform/`).

## Prerequisites

The environment is already set up: `.venv` is managed by uv (Python 3.11, torch
2.14.1+cu130), the GPU is an RTX 2080 Ti (11 GB), and the weights are cached in
`~/.cache/huggingface` (the SD-1.5 VAE, timm pit_b and visformer) and
`~/.cache/torch/hub/checkpoints` (the torchvision models). The data is 1000 PNGs in
`data/imagenet_eval/` (git-ignored). `src/download_imagenet_eval.py` recreates them,
but I did not run it this session.

## Run (agent path)

```bash
export HF_HUB_OFFLINE=1 PYTHONPATH=src

# One image, default config (T=150, K=4): ~10 s attack, ~13 s wall on the 2080 Ti
uv run python .claude/skills/run-latent-transform/driver.py attack --image 00110
# Fast check: fewer steps, and pick the objective / penalty / latent mode
uv run python .claude/skills/run-latent-transform/driver.py attack --steps 30 --objective ce --penalty-norm paper
uv run python .claude/skills/run-latent-transform/driver.py attack --steps 30 --latent-mode --penalty-norm l1

# End-to-end main.py: 2 images, 20 steps, one transfer target (~7 s wall)
uv run python .claude/skills/run-latent-transform/driver.py run --steps 20 --limit 2 --transfer-model vit_b_16 --run-name smoke_test

# PDF report for that run, and page 1 as a PNG so you can look at it
uv run python src/analyze_run.py --run-dir outputs/_driver/resnet50/smoke_test
pdftoppm -png -r 50 -f 1 -l 1 outputs/_driver/resnet50/smoke_test/report.pdf outputs/_driver/report_p
```

- **Output:** every driver output goes to `outputs/_driver/`, which is git-ignored.
  `attack` writes `<img>_<objective>_<norm>[_latent]_T<steps>_panel.png` and
  `..._adversarial.png`. `run` writes `outputs/_driver/<surrogate>/<run-name>/`, which
  has the same layout as a real run (`images/`, `run.log`, `run.json`, `results.json`,
  `<target>_predictions.csv`).
- **Options:** `--steps`, `--k` and `--smooth-every` override `cfg.T`, `cfg.K` and `cfg.N`
  for the driver process only. `--image` takes a path or a filename prefix such as
  `00110`. Any other `main.py` flag can follow `--` in `run` mode. Use
  `--transfer-model all` to evaluate all nine targets.
- **Reading the output:** `fooled=True` with `adv_pred != label` means the surrogate was
  fooled. **Look at the panel PNG.** Valid output looks like a slightly smoothed,
  VAE-reconstructed photo. A gray or noisy image means the attack diverged.

## Real experiments (human path)

```bash
uv run python -m vae.main --surrogate resnet50 --transfer-model all --run-name <name> --resume
```

`./run_experiments.sh`, `./run_ce_none.sh` and the other run scripts call bare
`python`, so they need `.venv` activated (it is in this shell). A full 1000-image run at
T=150 takes about 10 s per image, which is roughly 3 h for generation alone. Don't
start one to verify a change. Use the driver.

## Test

```bash
PYTHONPATH=src uv run python -m unittest discover -s tests -v
```

This uses tiny fake models and takes about 1 s (74 tests, all passing as of 2026-12-07).

## Gotchas

- `--run-name` and `--transfer-model` are required, and output goes to
  `outputs/<surrogate>/<run-name>/`. `src/main.py` is only a forwarder to `vae.main`.
- **Reusing a run name without `--resume` crashes** with `FileExistsError` on the run
  directory. With `--resume`, existing PNGs are **skipped, not regenerated**, so after
  you change the attack code, use a new `--run-name`.
- **The config is module globals in `src/config.py`.** `main.py` reads `cfg.T` and the
  other values at call time, which is why the driver can patch them before calling
  `main.main()`. The CLI also has `--steps` for real runs.
- **The margin objective saturates at 0 early.** With a small `kappa` (the old default was 0; it is now 9999), `eot_margin`
  reaches `0.000000` within about 30 steps on easy images, and after that only the
  penalty drives the loss. That is expected; it doesn't mean the attack is broken. Use
  `--kappa` or `--objective ce` to keep pushing.
- **`linf_255` is large (100–190)** even when the attack works. Epsilon is a soft penalty,
  and the VAE reconstruction alone moves pixels a lot. PSNR of about 23–26 dB is normal
  (the paper reports 22.26).
- **`analyze_all_runs.py` scans every `run.json` under `outputs/` recursively,** so it
  also writes reports for driver runs in `outputs/_driver/`. Delete
  `outputs/_driver/resnet50/` before you batch-analyze if you don't want that.
- Without `HF_HUB_OFFLINE=1`, diffusers calls the Hub on every load and warns about
  `HF_TOKEN`. It still works online. The `accelerate not found` warning is harmless.

## Troubleshooting

- `FileExistsError: [Errno 17] File exists: '.../outputs/_driver/resnet50/smoke_test'`:
  pick a new `--run-name` (the driver defaults to `smoke_<timestamp>`), or delete the directory.
- `main.py: error: the following arguments are required: --run-name`: add `--run-name`.

