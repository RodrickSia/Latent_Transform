#!/usr/bin/env bash
# No OPS (EOT k = 4), hard-clip in-loop bound at eps = 8/255.
# Margin kappa 9999, no penalty, 150 steps, 1,000 images.
#
# Usage: nohup setsid ./run_noops_clip_eps8.sh > /dev/null 2>&1 &
set -uo pipefail
cd "$(dirname "$0")" || exit 1
export PYTHONPATH=src

name=resnet50_margin_kappa9999_none_linf8_clip
uv run python -m vae.main \
    --surrogate resnet50 --transfer-model all --run-name "$name" \
    --objective margin --kappa 9999 --penalty-norm none --linf-eps 8 --bound hard --resume \
    > "outputs/resnet50/$name.stdout.log" 2>&1
