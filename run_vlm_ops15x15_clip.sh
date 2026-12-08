#!/usr/bin/env bash
# VLM zero-shot ImageNet with the best ImageNet classification config (resnet50_margin_kappa9999_none_linf16_ops15x15_clip):
# CW margin kappa 9999, no penalty, in-loop L-inf eps 16 hard clip, OPS 15 neighbours x 15 operator chains
# (226 gradients per step), 150 steps, all VLM targets. One run per CLIP surrogate, run sequentially (one GPU job at a time).
# --resume: re-running continues unfinished runs.
#
# Usage: nohup setsid ./run_vlm_ops15x15_clip.sh > /dev/null 2>&1 &
#        SURROGATES="clip_b16" ./run_vlm_ops15x15_clip.sh
set -uo pipefail
cd "$(dirname "$0")" || exit 1
export HF_HUB_DISABLE_PROGRESS_BARS=1

SURROGATES="${SURROGATES:-clip_b16 clip_b32}"
EPS="${EPS:-16}"
name="margin_kappa9999_none_linf${EPS}_ops15x15_clip"

status=0
for surrogate in $SURROGATES; do
    out="outputs/vlm/zeroshot_imagenet/${surrogate}"
    mkdir -p "$out"
    uv run python -m vlm.main \
        --task zeroshot --dataset imagenet \
        --surrogate "$surrogate" --targets all \
        --objective margin --kappa 9999 --penalty-norm none \
        --linf-eps "$EPS" --bound hard \
        --ops-neighbors 15 --ops-operators 15 --ops-beta 2.0 \
        --run-name "$name" --resume > "${out}/${name}.stdout.log" 2>&1 || status=1
done
exit "$status"
