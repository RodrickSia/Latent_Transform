#!/usr/bin/env bash
# Insertion/deletion faithfulness of the in-loop attack's diff map, per budget.
# The classifier scored on every step is the run's own surrogate.
#
# Usage: ./run_explain_inloop.sh                         (resnet50, eps 8 16 20, all 1000 images)
#        SURROGATE=vit_b_16 ./run_explain_inloop.sh
#        EPS="8" LIMIT=200 ./run_explain_inloop.sh
set -uo pipefail
cd "$(dirname "$0")" || exit 1
export PYTHONPATH=src

SURROGATE="${SURROGATE:-resnet50}"
EPS="${EPS:-8 16 20}"
LIMIT="${LIMIT:-0}"
for e in $EPS; do
    run="${SURROGATE}_margin_kappa9999_none_linf${e}"
    out="src/explainability/results/${run}"
    mkdir -p "$out"
    uv run python -m explainability.eval --run-dir "outputs/${SURROGATE}/${run}" --model "$SURROGATE" --limit "$LIMIT" > "$out/eval_1000.log" 2>&1 \
        && uv run python -m explainability.plot_curves --run "$run" --model "$SURROGATE" >> "$out/eval_1000.log" 2>&1
    echo "$(date) ${run} exit=$?" >> "src/explainability/results/explain_inloop_chain.log"
done
