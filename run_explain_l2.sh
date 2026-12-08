#!/usr/bin/env bash
# Insertion/deletion faithfulness of the diff map for the L2-penalty ResNet-50 runs, all 1000 images.
# Runs one after another; a run that is still generating is waited for (polls run.json every 10 min).
#
# Usage: ./run_explain_l2.sh
#        RUNS="resnet50_margin_kappa9999_l2_pixel" ./run_explain_l2.sh
set -uo pipefail
cd "$(dirname "$0")" || exit 1
export PYTHONPATH=src

RUNS="${RUNS:-resnet50_margin_kappa9999_l2_pixel resnet50_margin_kappa9999_l2w0.5_linf8 resnet50_margin_kappa9999_l2w0.5_linf16 resnet50_margin_kappa9999_l2w0.5_linf20}"
for run in $RUNS; do
    until python3 -c "import json,sys; sys.exit(0 if json.load(open('outputs/resnet50/$run/run.json')).get('status')=='completed' else 1)" 2>/dev/null; do sleep 600; done
    out="src/explainability/results/${run}"
    mkdir -p "$out"
    uv run python -m explainability.eval --run-dir "outputs/resnet50/${run}" --model resnet50 --limit 0 > "$out/eval_1000.log" 2>&1 \
        && uv run python -m explainability.plot_curves --run "$run" --model resnet50 >> "$out/eval_1000.log" 2>&1
    echo "$(date) ${run} exit=$?" >> src/explainability/results/explain_inloop_chain.log
done
