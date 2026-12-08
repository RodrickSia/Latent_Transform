#!/usr/bin/env bash
# Insertion/deletion faithfulness of the OPS runs' diff maps (raw, then Gaussian-smoothed sigma 2 and 8).
# The classifier scored on every step is the run's surrogate (resnet50).
#
# Usage: nohup setsid ./run_explain_ops.sh > /dev/null 2>&1 &
#        LIMIT=100 ./run_explain_ops.sh          (quick check on the first 100 images)
set -uo pipefail
cd "$(dirname "$0")" || exit 1
export PYTHONPATH=src

LIMIT="${LIMIT:-0}"
LOG=src/explainability/results/explain_ops_chain.log
for job in "resnet50_margin_kappa9999_none_linf16_ops5x4 0" "resnet50_margin_kappa9999_l2w0.5_linf16_ops5x4 0" \
           "resnet50_margin_kappa9999_none_linf16_ops5x4 2" "resnet50_margin_kappa9999_none_linf16_ops5x4 8"; do
    set -- $job; run=$1; s=$2
    if [ "$s" = 0 ]; then out="src/explainability/results/$run"; else out="src/explainability/results/${run}_smooth$s"; fi
    mkdir -p "$out"
    uv run python -m explainability.eval --run-dir "outputs/resnet50/$run" --model resnet50 --limit "$LIMIT" \
        --smooth-sigma "$s" > "$out/eval_1000.log" 2>&1
    rc=$?
    if [ "$s" = 0 ]; then
        uv run python -m explainability.plot_curves --run "$run" --model resnet50 >> "$out/eval_1000.log" 2>&1
    fi
    echo "$(date) $run sigma=$s exit=$rc" >> "$LOG"
done
