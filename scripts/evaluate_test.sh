#!/bin/bash
# Held-out test-slice evaluation. Mirrors scripts/evaluate.sh but writes
# scoring/scores_test.json and uses eval/test/.

set -e

cd /home/user

mkdir -p scoring

ARTIFACT_DIR="${1:-outputs/toy}"
EVAL_KIND="${OMEGA_EVAL_KIND:-toy}"

if [ "$EVAL_KIND" = "synthetic_driving" ]; then
  python eval/test/evaluate.py \
    --kind synthetic_driving \
    --artifact-dir "$ARTIFACT_DIR" \
    --scores scoring/scores_test.json \
    --summary scoring/summary_synthetic_driving_test.json \
    --experiment-name "${OMEGA_EXPERIMENT_NAME:-goal_conditioned_controllability}" \
    --method-source-scores scoring/scores_train.json \
    ${OMEGA_EVAL_APPEND:+--append}
else
  python eval/test/evaluate.py \
    --kind toy \
    --artifact-dir "$ARTIFACT_DIR" \
    --scores scoring/scores_test.json \
    --summary scoring/summary_toy_test.json \
    --experiment-name "${OMEGA_EXPERIMENT_NAME:-appendix_toy_manifold_guidance}" \
    --method-source-scores scoring/scores_train.json \
    ${OMEGA_EVAL_APPEND:+--append}
fi
