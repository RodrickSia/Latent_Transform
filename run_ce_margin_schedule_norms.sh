#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")" || exit 1
export PYTHONPATH=src

# echo "Waiting 5 hours before starting..."
# sleep 5h

# Pixel-space penalty (no --latent-mode), over each penalty norm.
for objective in ce margin; do
    for norm in none l1 l2 paper; do
        python src/main.py \
            --surrogate resnet50 \
            --transfer-model all \
            --objective "$objective" \
            --penalty-norm "$norm" \
            --lr-schedule \
            --run-name "resnet50_${objective}_schedule_${norm}_pixel" \
            --resume
    done
done
