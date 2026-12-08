#!/usr/bin/env bash
# Original LTA settings (CE loss, paper penalty, weight 10) with the in-loop L-inf budget of 16/255 (hard clip, default).
set -uo pipefail
cd "$(dirname "$0")" || exit 1
export PYTHONPATH=src
run=resnet50_ce_paper_linf16
uv run python -m vae.main --surrogate resnet50 --transfer-model all \
    --objective ce --penalty-norm paper --penalty-weight 10 --linf-eps 16 \
    --run-name "$run" --resume > "outputs/resnet50/${run}.stdout.log" 2>&1
