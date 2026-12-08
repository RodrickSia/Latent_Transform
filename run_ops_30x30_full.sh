#!/usr/bin/env bash
# OPS at the paper's sample count (30 neighbours x 30 operator chains = 901 gradients per step) on all 1,000 images.
# Margin kappa 9999, no penalty, in-loop eps 16, 150 steps. The first 200 images were copied from the
# finished 200-image run (identical settings), so --resume only attacks the remaining 800 (about 6 min each).
#
# Usage: nohup setsid ./run_ops_30x30_full.sh > /dev/null 2>&1 &
set -uo pipefail
cd "$(dirname "$0")" || exit 1
export PYTHONPATH=src

name=resnet50_margin_kappa9999_none_linf16_ops30x30
uv run python -m vae.main \
    --surrogate resnet50 --transfer-model all --run-name "$name" \
    --objective margin --kappa 9999 --penalty-norm none --linf-eps 16 \
    --ops-neighbors 30 --ops-operators 30 --ops-beta 2.0 --resume \
    > "outputs/resnet50/$name.stdout.log" 2>&1
