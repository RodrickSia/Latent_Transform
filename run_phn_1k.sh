#!/usr/bin/env bash
# Train PHN-LS and PHN-EPO with an L2 and an L1 pixel penalty on the 1000 images in
# data/imagenet_eval, then build each front. Runs one after another (parallel GPU
# runs ran out of memory before). Finished steps are skipped on a re-run.
#
# NOTE: these are also the evaluation images, so the fronts are measured on the
# images the hypernetwork trained on. Use a disjoint --train-dir for a fair front.
#
# Usage: ./run_phn_1k.sh            (ITERATIONS=2000, N_RAYS=7)
#        ITERATIONS=500 ./run_phn_1k.sh
set -euo pipefail

cd "$(dirname "$0")" || exit 1
export PYTHONPATH=src

ITERATIONS="${ITERATIONS:-2000}"
N_RAYS="${N_RAYS:-7}"
# Rough magnitude match to the attack loss (~1-3): L2 penalty is ~30, mean-L1 is ~0.1.
declare -A SCALE=([l2]=0.1 [l1]=20)
# Bound on the latent residual (0 = off). L1 needs it: without it, attack-heavy rays drift
# to |z| of thousands and the fp16 VAE decoder returns NaN (step 437 of the first L1 run).
# L2 stays unbounded to match the finished phn_ls_l2_pixel_1k run.
declare -A MAX_DELTA=([l2]=0 [l1]=500)

for solver in ls epo; do
    for norm in l2 l1; do
        name="phn_${solver}_${norm}_pixel_1k"
        if [ ! -f "outputs/phn/$name/hnet.pt" ]; then
            uv run python -m phn_attack.train \
                --solver "$solver" \
                --run-name "$name" \
                --train-dir data/imagenet_eval \
                --allow-eval-overlap \
                --penalty-norm "$norm" \
                --penalty-scale "${SCALE[$norm]}" \
                --max-delta "${MAX_DELTA[$norm]}" \
                --iterations "$ITERATIONS"
        fi
        if [ ! -f "outputs/phn/$name/front.json" ]; then
            uv run python -m phn_attack.evaluate --run-name "$name" --n-rays "$N_RAYS"
        fi
    done
done
