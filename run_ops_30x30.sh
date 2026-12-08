#!/usr/bin/env bash
# OPS at the paper's sample count (30 neighbours x 30 operator chains = 901 gradients per step),
# otherwise the best-transfer setting: margin kappa 9999, no penalty, in-loop eps 16, 150 steps.
# First 200 images only (about 6 min per image).
#
# Usage: nohup setsid ./run_ops_30x30.sh > /dev/null 2>&1 &
set -uo pipefail
cd "$(dirname "$0")" || exit 1
export PYTHONPATH=src

name=resnet50_margin_kappa9999_none_linf16_ops30x30_200img
uv run python -m vae.main \
    --surrogate resnet50 --transfer-model all --run-name "$name" --limit 200 \
    --objective margin --kappa 9999 --penalty-norm none --linf-eps 16 \
    --ops-neighbors 30 --ops-operators 30 --ops-beta 2.0 --resume \
    > "outputs/resnet50/$name.stdout.log" 2>&1
