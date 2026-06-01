#!/bin/bash
# Visible train-slice evaluation. Mirrors scripts/evaluate.sh but writes
# scoring/scores_train.json and uses eval/train/.

set -e

cd /home/user

mkdir -p scoring

ARTIFACT_DIR="${1:-outputs/toy}"
EVAL_KIND="${OMEGA_EVAL_KIND:-toy}"

if [ "$EVAL_KIND" = "synthetic_driving" ]; then
  python eval/train/evaluate.py \
    --kind synthetic_driving \
    --artifact-dir "$ARTIFACT_DIR" \
    --scores scoring/scores_train.json \
    --summary scoring/summary_synthetic_driving_train.json \
    --experiment-name "${OMEGA_EXPERIMENT_NAME:-goal_conditioned_controllability}" \
    ${OMEGA_EVAL_APPEND:+--append}
else
  python eval/train/evaluate.py \
    --kind toy \
    --artifact-dir "$ARTIFACT_DIR" \
    --scores scoring/scores_train.json \
    --summary scoring/summary_toy_train.json \
    --experiment-name "${OMEGA_EXPERIMENT_NAME:-appendix_toy_manifold_guidance}" \
    ${OMEGA_EVAL_APPEND:+--append}
fi
