#!/usr/bin/env bash
# VLM baseline: zero-shot ImageNet, in-loop L-inf eps 16 (hard bound), CW margin kappa 9999,
# no pixel penalty (same setting as resnet50_margin_kappa9999_none_linf16), all VLM targets.
# One run per CLIP surrogate, both in parallel. --resume: re-running continues unfinished runs.
#
# Usage: ./run_vlm_baseline.sh                      (clip_b16 and clip_b32, eps 16)
#        SURROGATES="clip_b16" EPS=8 ./run_vlm_baseline.sh
set -uo pipefail
cd "$(dirname "$0")" || exit 1
export HF_HUB_DISABLE_PROGRESS_BARS=1

SURROGATES="${SURROGATES:-clip_b16 clip_b32}"
EPS="${EPS:-16}"
TASK="${TASK:-zeroshot}"
DATASET="${DATASET:-imagenet}"

status=0
for surrogate in $SURROGATES; do
    name="margin_kappa9999_none_linf${EPS}"
    out="outputs/vlm/${TASK}_${DATASET}/${surrogate}"
    mkdir -p "$out"
    uv run python -m vlm.main \
        --task "$TASK" --dataset "$DATASET" \
        --surrogate "$surrogate" --targets all \
        --objective margin --kappa 9999 --penalty-norm none \
        --linf-eps "$EPS" \
        --run-name "$name" --resume > "${out}/${name}.stdout.log" 2>&1 &
done
wait || status=1
exit "$status"
