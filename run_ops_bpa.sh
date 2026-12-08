#!/usr/bin/env bash
# Best-transfer OPS setting (no penalty, in-loop eps 16, OPS 5x4, 150 steps) with the BPA backward pass.
# Afterwards resumes the 300-step OPS run (run_ops_300.sh, which has --resume).
#
# Usage: nohup setsid ./run_ops_bpa.sh > /dev/null 2>&1 &
set -uo pipefail
cd "$(dirname "$0")" || exit 1
export PYTHONPATH=src

name=resnet50_margin_kappa9999_none_linf16_ops5x4_bpa
uv run python -m vae.main \
    --surrogate resnet50 --transfer-model all --run-name "$name" \
    --objective margin --kappa 9999 --penalty-norm none --linf-eps 16 \
    --ops-neighbors 5 --ops-operators 4 --ops-beta 2.0 \
    --backward bpa --bpa-temperature 10 --resume \
    > "outputs/resnet50/$name.stdout.log" 2>&1

./run_ops_300.sh
