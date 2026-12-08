#!/usr/bin/env bash
# No OPS (EOT k = 4) with the hard-clip in-loop bound (default --bound hard).
# Margin kappa 9999, no penalty, eps 16, 150 steps, 1,000 images.
# Waits for the OPS 15x15 hard-clip run to finish first.
#
# Usage: nohup setsid ./run_noops_clip.sh > /dev/null 2>&1 &
set -uo pipefail
cd "$(dirname "$0")" || exit 1
export PYTHONPATH=src

while pgrep -f "^bash ./run_ops_15x15_clip\.sh" > /dev/null; do sleep 60; done

name=resnet50_margin_kappa9999_none_linf16_clip
uv run python -m vae.main \
    --surrogate resnet50 --transfer-model all --run-name "$name" \
    --objective margin --kappa 9999 --penalty-norm none --linf-eps 16 --bound hard --resume \
    > "outputs/resnet50/$name.stdout.log" 2>&1
