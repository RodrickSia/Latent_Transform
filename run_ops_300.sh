#!/usr/bin/env bash
# No-penalty OPS run with 300 steps (vs 150 in resnet50_margin_kappa9999_none_linf16_ops5x4).
# Waits for the OPS explainability chain to free the GPU first.
#
# Usage: nohup setsid ./run_ops_300.sh > /dev/null 2>&1 &
set -uo pipefail
cd "$(dirname "$0")" || exit 1
export PYTHONPATH=src

while pgrep -f run_explain_ops.sh > /dev/null; do sleep 60; done

name=resnet50_margin_kappa9999_none_linf16_ops5x4_T300
uv run python -m vae.main \
    --surrogate resnet50 --transfer-model all --run-name "$name" \
    --objective margin --kappa 9999 --penalty-norm none --linf-eps 16 \
    --ops-neighbors 5 --ops-operators 4 --ops-beta 2.0 \
    --steps 300 --resume \
    > "outputs/resnet50/$name.stdout.log" 2>&1
