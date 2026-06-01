#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -e

cd /home/user

OUT_DIR="${1:-outputs/toy_baseline}"
CKPT="${2:-checkpoints/toy_baseline_ddpm.pt}"

python -m baseline.standard_ddpm \
  --output-dir "$OUT_DIR" \
  --checkpoint-out "$CKPT" \
  --device "${OMEGA_DEVICE:-cuda}" \
  --train-steps "${OMEGA_TRAIN_STEPS:-4000}" \
  --samples "${OMEGA_SAMPLES:-2048}" \
  --diffusion-steps "${OMEGA_DIFFUSION_STEPS:-100}"
