#!/usr/bin/env bash
# Download ImageNet-S919 annotations (LUSSeg/ImageNet-S GitHub release, no account needed),
# then keep the validation masks for the 1,000 evaluation images in data/imagenet_eval_masks/imagenet_s/.
#
# Usage: ./scripts/download_imagenet_s_masks.sh [work_dir]
set -euo pipefail
cd "$(dirname "$0")/.."
WORK="${1:-/tmp/imagenet_s_download}"
URL="https://github.com/LUSSeg/ImageNet-S/releases/download/ImageNet-S/ImageNetS919-5f7f58ae1003d21da9409a8576bf7680.zip"
LABELS="https://raw.githubusercontent.com/tensorflow/models/master/research/slim/datasets/imagenet_2012_validation_synset_labels.txt"
mkdir -p "$WORK"
[ -f "$WORK/S919.zip" ] || curl -sSfL -o "$WORK/S919.zip" "$URL"
echo "5f7f58ae1003d21da9409a8576bf7680  $WORK/S919.zip" | md5sum -c -
(cd "$WORK" && unzip -q -o S919.zip "ImageNetS919/validation-segmentation/*")
[ -f "$WORK/val_synsets.txt" ] || curl -sSfL -o "$WORK/val_synsets.txt" "$LABELS"
PYTHONPATH=src uv run python -m explainability.imagenet_s_masks \
    --masks "$WORK/ImageNetS919/validation-segmentation" --val-synsets "$WORK/val_synsets.txt"
