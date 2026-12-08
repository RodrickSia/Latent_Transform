#!/usr/bin/env bash
# Best-transfer OPS setting (no penalty, in-loop eps 16, OPS 5x4, 150 steps) with cross-entropy instead of the CW margin.
# Waits until the BPA run and the 300-step run (run_ops_bpa.sh -> run_ops_300.sh) have finished.
#
# Usage: nohup setsid ./run_ops_ce.sh > /dev/null 2>&1 &
set -uo pipefail
cd "$(dirname "$0")" || exit 1
export PYTHONPATH=src

while pgrep -f "^bash ./run_ops_(bpa|300)\.sh" > /dev/null; do sleep 60; done

name=resnet50_ce_none_linf16_ops5x4
uv run python -m vae.main \
    --surrogate resnet50 --transfer-model all --run-name "$name" \
    --objective ce --penalty-norm none --linf-eps 16 \
    --ops-neighbors 5 --ops-operators 4 --ops-beta 2.0 --resume \
    > "outputs/resnet50/$name.stdout.log" 2>&1
