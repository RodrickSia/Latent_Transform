#!/usr/bin/env bash
# Insertion/deletion faithfulness of the CLIP zero-shot attack's diff map, scored with each run's own surrogate
# as a zero-shot ImageNet classifier. All 1000 images.
#
# Usage: ./run_explain_clip.sh            (clip_b16 and clip_b32)
#        SURROGATES="clip_b16" LIMIT=100 ./run_explain_clip.sh
set -uo pipefail
cd "$(dirname "$0")" || exit 1
export PYTHONPATH=src HF_HUB_DISABLE_PROGRESS_BARS=1

SURROGATES="${SURROGATES:-clip_b16 clip_b32}"
LIMIT="${LIMIT:-0}"
RUN="margin_kappa9999_none_linf16"
for s in $SURROGATES; do
    name="${s}_${RUN}"
    out="src/explainability/results/${name}"
    mkdir -p "$out"
    uv run python -m explainability.eval --run-dir "outputs/vlm/zeroshot_imagenet/${s}/${RUN}" --model "$s" --limit "$LIMIT" > "$out/eval_1000.log" 2>&1 \
        && uv run python -m explainability.plot_curves --run "$name" --model "$s" >> "$out/eval_1000.log" 2>&1
    echo "$(date) ${name} exit=$?" >> src/explainability/results/explain_clip_chain.log
done
