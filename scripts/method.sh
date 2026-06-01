#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

OUT_DIR="${1:-outputs/toy}"
CKPT="${2:-checkpoints/toy_ddpm.pt}"
if [ "$#" -ge 1 ]; then
  shift
fi
if [ "$#" -ge 1 ]; then
  shift
fi

python -m method.omega_toy \
  --output-dir "$OUT_DIR" \
  --checkpoint-out "$CKPT" \
  --device "${OMEGA_DEVICE:-cuda}" \
  --train-steps "${OMEGA_TRAIN_STEPS:-4000}" \
  --samples "${OMEGA_SAMPLES:-2048}" \
  --diffusion-steps "${OMEGA_DIFFUSION_STEPS:-100}" \
  "$@"

bash scripts/evaluate.sh "$OUT_DIR"
