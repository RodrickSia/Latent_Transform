#!/usr/bin/env bash
# Sweep the in-loop L-inf budget (--linf-eps, 0-255 scale) with the best transfer
# setting (CW margin, kappa 9999, no pixel penalty), evaluated on all nine models.
# Runs JOBS at a time; every run uses --resume, so re-running the script picks up
# interrupted runs and skips finished images.
#
# Usage: ./run_linf_sweep.sh                         (resnet50, eps 4 8 12 16 20 25, JOBS=3)
#        EPS="8 16" JOBS=2 ./run_linf_sweep.sh
#        SURROGATE=vit_b_16 ./run_linf_sweep.sh
set -uo pipefail

cd "$(dirname "$0")" || exit 1
export PYTHONPATH=src

SURROGATE="${SURROGATE:-resnet50}"
EPS="${EPS:-4 8 12 16 20 25}"
JOBS="${JOBS:-3}"
mkdir -p "outputs/${SURROGATE}"

status=0
running=0
for eps in $EPS; do
    name="${SURROGATE}_margin_kappa9999_none_linf${eps}"
    uv run python src/main.py \
        --surrogate "$SURROGATE" \
        --transfer-model all \
        --objective margin \
        --kappa 9999 \
        --penalty-norm none \
        --linf-eps "$eps" \
        --run-name "$name" \
        --resume > "outputs/${SURROGATE}/${name}.stdout.log" 2>&1 &
    running=$((running + 1))
    if [ "$running" -ge "$JOBS" ]; then
        wait -n || status=1
        running=$((running - 1))
    fi
done
while [ "$running" -gt 0 ]; do
    wait -n || status=1
    running=$((running - 1))
done
exit "$status"
