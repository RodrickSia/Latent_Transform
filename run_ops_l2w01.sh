#!/usr/bin/env bash
# Best-transfer OPS setting (margin kappa 9999, in-loop eps 16, OPS 5x4, 300 steps) with a weak L2 penalty (weight 0.1).
# Waits until the queued OPS runs (BPA -> 300 steps -> CE) have finished.
#
# Usage: nohup setsid ./run_ops_l2w01.sh > /dev/null 2>&1 &
set -uo pipefail
cd "$(dirname "$0")" || exit 1
export PYTHONPATH=src

while pgrep -f "^bash ./run_ops_(bpa|300|ce)\.sh" > /dev/null; do sleep 60; done

name=resnet50_margin_kappa9999_l2w0.1_linf16_ops5x4_T300
uv run python -m vae.main \
    --surrogate resnet50 --transfer-model all --run-name "$name" \
    --objective margin --kappa 9999 --penalty-norm l2 --penalty-weight 0.1 --linf-eps 16 \
    --ops-neighbors 5 --ops-operators 4 --ops-beta 2.0 --steps 300 --resume \
    > "outputs/resnet50/$name.stdout.log" 2>&1
