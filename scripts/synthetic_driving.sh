#!/bin/bash
# Run the scaled synthetic multi-agent driving OMEGA experiment.

set -e

cd /home/user

OUT_DIR="${1:-outputs/synthetic_driving}"
CKPT="${2:-checkpoints/synthetic_driving_ddpm.pt}"

python -m method.synthetic_driving_omega \
  --output-dir "$OUT_DIR" \
  --checkpoint-out "$CKPT" \
  --device "${OMEGA_DEVICE:-cuda}" \
  --train-steps "${OMEGA_DRIVING_TRAIN_STEPS:-3500}" \
  --samples "${OMEGA_DRIVING_SAMPLES:-1024}" \
  --diffusion-steps "${OMEGA_DRIVING_DIFFUSION_STEPS:-96}" \
  --guidance-steps "${OMEGA_DRIVING_GUIDANCE_STEPS:-10}" \
  --guidance-step-size "${OMEGA_DRIVING_GUIDANCE_STEP_SIZE:-0.025}" \
  --kappa "${OMEGA_DRIVING_KAPPA:-2.5}" \
  --goal-weight "${OMEGA_DRIVING_GOAL_WEIGHT:-3.0}" \
  --single-agent-weight "${OMEGA_DRIVING_SINGLE_AGENT_WEIGHT:-3.0}" \
  --interaction-weight "${OMEGA_DRIVING_INTERACTION_WEIGHT:-2.0}"

OMEGA_EVAL_KIND=synthetic_driving \
OMEGA_EXPERIMENT_NAME=goal_conditioned_controllability \
OMEGA_EVAL_APPEND=1 \
  bash scripts/evaluate.sh "$OUT_DIR"
