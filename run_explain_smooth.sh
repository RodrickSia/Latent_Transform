#!/usr/bin/env bash
# Insertion/deletion with a Gaussian-smoothed diff map as the importance order (--smooth-sigma).
# Each (run, sigma) pair is scored with the run's own surrogate on all 1000 images; all pairs run in parallel.
#
# Usage: ./run_explain_smooth.sh
#        SIGMAS="4" PAIRS="resnet50:resnet50_margin_kappa9999_l2w0.5_linf16" ./run_explain_smooth.sh
set -uo pipefail
cd "$(dirname "$0")" || exit 1
export PYTHONPATH=src
SIGMAS="${SIGMAS:-2 4 8}"
PAIRS="${PAIRS:-resnet50:resnet50_margin_kappa9999_l2w0.5_linf16 vit_b_16:vit_b_16_margin_kappa9999_none_pixel}"
for pair in $PAIRS; do
    model="${pair%%:*}"; run="${pair#*:}"
    for s in $SIGMAS; do
        out="src/explainability/results/${run}_smooth${s}"; mkdir -p "$out"
        ( uv run python -m explainability.eval --run-dir "outputs/${model}/${run}" --model "$model" --limit 0 --smooth-sigma "$s" > "$out/eval_1000.log" 2>&1 \
            && uv run python -m explainability.plot_curves --run "${run}_smooth${s}" --model "$model" >> "$out/eval_1000.log" 2>&1
          echo "$(date) ${run}_smooth${s} exit=$?" >> src/explainability/results/explain_inloop_chain.log ) &
    done
done
wait
