#!/usr/bin/env bash
# PCA-RGB figure of the pretrained (not fine-tuned) backbones on a few test images per concept.
# Usage: bash launch_pca_rgb_pretrained.sh [OUTPUT_DIR]   (default /workspace/eval/pca_rgb). Run in the dinov3 env.
set -euo pipefail

OUTPUT_DIR=${1:-/workspace/eval/pca_rgb}

python -u "$(dirname "${BASH_SOURCE[0]}")/figures/make_pca_rgb_figure.py" \
  --mammo-fm-codebase /workspace/Mammo-FM/src/codebase \
  --concepts Mass "Suspicious Calcification" "Focal Asymmetry" --num-images 2 --grid 48 28 \
  --output-dir "$OUTPUT_DIR"
