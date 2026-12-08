#!/usr/bin/env bash
# Wait until no attack run (src/main.py) is left on the GPU, then start the
# ViT-B/16-surrogate in-loop sweep (eps 8 and 16 first).
cd "$(dirname "$0")" || exit 1
while ps -eo args | grep -q "[s]rc/main.py"; do sleep 300; done
echo "$(date) resnet50 sweep finished; starting vit_b_16 sweep"
SURROGATE=vit_b_16 EPS="8 16 20 25 4 12" JOBS=3 ./run_linf_sweep.sh
echo "$(date) vit_b_16 sweep exited with status $?"
