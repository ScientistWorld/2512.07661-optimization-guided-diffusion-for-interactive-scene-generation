#!/bin/bash
# Held-out test-slice evaluation. Mirrors scripts/evaluate.sh but writes
# scoring/scores_test.json and uses eval/test/.

set -e

cd /home/user

mkdir -p scoring

ARTIFACT_DIR="${1:-outputs/toy}"
EVAL_KIND="${OMEGA_EVAL_KIND:-all}"

run_toy() {
  local artifact_dir="$1"
  local experiment_name="$2"
  local summary_path="$3"
  shift 3
  python eval/test/evaluate.py \
    --kind toy \
    --artifact-dir "$artifact_dir" \
    --scores scoring/scores_test.json \
    --summary "$summary_path" \
    --experiment-name "$experiment_name" \
    --method-source-scores scoring/scores_train.json \
    "$@"
}

run_synthetic() {
  local artifact_dir="$1"
  shift
  python eval/test/evaluate.py \
    --kind synthetic_driving \
    --artifact-dir "$artifact_dir" \
    --scores scoring/scores_test.json \
    --summary scoring/summary_synthetic_driving_test.json \
    --experiment-name goal_conditioned_controllability \
    --method-source-scores scoring/scores_train.json \
    "$@"
}

case "$EVAL_KIND" in
  synthetic_driving)
    run_synthetic "$ARTIFACT_DIR" ${OMEGA_EVAL_APPEND:+--append}
    ;;
  toy)
    run_toy "$ARTIFACT_DIR" "${OMEGA_EXPERIMENT_NAME:-appendix_toy_manifold_guidance}" \
      scoring/summary_toy_test.json ${OMEGA_EVAL_APPEND:+--append}
    ;;
  toy_left)
    run_toy "$ARTIFACT_DIR" appendix_toy_manifold_guidance_left \
      scoring/summary_toy_left_test.json ${OMEGA_EVAL_APPEND:+--append}
    ;;
  all)
    run_toy "${OMEGA_TOY_ARTIFACT_DIR:-outputs/toy}" appendix_toy_manifold_guidance \
      scoring/summary_toy_test.json
    run_toy "${OMEGA_TOY_LEFT_ARTIFACT_DIR:-outputs/toy_left}" appendix_toy_manifold_guidance_left \
      scoring/summary_toy_left_test.json --append
    run_synthetic "${OMEGA_SYNTHETIC_ARTIFACT_DIR:-outputs/synthetic_driving}" --append
    ;;
  *)
    echo "unknown OMEGA_EVAL_KIND: $EVAL_KIND" >&2
    exit 2
    ;;
esac
