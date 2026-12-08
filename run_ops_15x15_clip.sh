#!/usr/bin/env bash
# OPS 15 neighbours x 15 operator chains (226 gradients per step) with the hard-clip in-loop bound
# (straight-through, replaces the old tanh bound). Margin kappa 9999, no penalty, eps 16, 150 steps, 1,000 images.
#
# Usage: nohup setsid ./run_ops_15x15_clip.sh > /dev/null 2>&1 &
set -uo pipefail
cd "$(dirname "$0")" || exit 1
export PYTHONPATH=src

name=resnet50_margin_kappa9999_none_linf16_ops15x15_clip
uv run python -m vae.main \
    --surrogate resnet50 --transfer-model all --run-name "$name" \
    --objective margin --kappa 9999 --penalty-norm none --linf-eps 16 \
    --ops-neighbors 15 --ops-operators 15 --ops-beta 2.0 --resume \
    > "outputs/resnet50/$name.stdout.log" 2>&1
