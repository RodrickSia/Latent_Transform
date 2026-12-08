#!/usr/bin/env bash
# LTA baseline faithful to the paper (arXiv 2603.06311) on zero-shot ImageNet classification:
# CE loss, paper penalty mean(relu(|x_adv - x| - eps)) with weight 10 and eps 16/255, no L-inf clip,
# no OPS, constant lr 0.1, 150 steps, EOT k=4, latent smoothing every 10 steps.
# Same 1000 images, surrogates and 16 targets as run_vlm_baseline.sh.
set -uo pipefail
cd "$(dirname "$0")" || exit 1
export HF_HUB_DISABLE_PROGRESS_BARS=1

SURROGATES="${SURROGATES:-clip_b16 clip_b32}"
name="ce_paper_pixel"
status=0
for surrogate in $SURROGATES; do
    out="outputs/vlm/zeroshot_imagenet/${surrogate}"
    mkdir -p "$out"
    uv run python -m vlm.main \
        --task zeroshot --dataset imagenet \
        --surrogate "$surrogate" --targets all \
        --objective ce --penalty-norm paper --penalty-weight 10 \
        --run-name "$name" --resume > "${out}/${name}.stdout.log" 2>&1 &
done
wait || status=1
exit "$status"
