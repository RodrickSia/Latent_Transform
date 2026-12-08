#!/usr/bin/env bash
# In-loop L-inf budget plus an L2 pixel penalty (margin loss, kappa 9999), all nine models.
# The L2 term is a norm, so its gradient does not shrink with the perturbation: the default
# weight (config.LAMBDA = 10) kills the in-loop attack. 0.5 was calibrated on 5 images at eps 8
# (5/5 fooled, ~40% smaller change); 1.0 already fails on 3 of 5, 2.0 on all.
#
# Usage: ./run_l2_inloop.sh                              (resnet50, eps 8 16 20, weight 0.5, JOBS=1)
#        EPS="16 20" JOBS=2 ./run_l2_inloop.sh
#        PENALTY_WEIGHT=0.3 SURROGATE=vit_b_16 ./run_l2_inloop.sh
set -uo pipefail
cd "$(dirname "$0")" || exit 1
export PYTHONPATH=src

SURROGATE="${SURROGATE:-resnet50}"
EPS="${EPS:-8 16 20}"
JOBS="${JOBS:-1}"
PENALTY_WEIGHT="${PENALTY_WEIGHT:-0.5}"
mkdir -p "outputs/${SURROGATE}"

status=0; running=0
for eps in $EPS; do
    name="${SURROGATE}_margin_kappa9999_l2w${PENALTY_WEIGHT}_linf${eps}"
    uv run python src/main.py \
        --surrogate "$SURROGATE" --transfer-model all \
        --objective margin --kappa 9999 \
        --penalty-norm l2 --penalty-weight "$PENALTY_WEIGHT" \
        --linf-eps "$eps" --run-name "$name" --resume > "outputs/${SURROGATE}/${name}.stdout.log" 2>&1 &
    running=$((running + 1))
    if [ "$running" -ge "$JOBS" ]; then wait -n || status=1; running=$((running - 1)); fi
done
while [ "$running" -gt 0 ]; do wait -n || status=1; running=$((running - 1)); done
exit "$status"
