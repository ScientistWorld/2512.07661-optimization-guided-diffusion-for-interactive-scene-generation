#!/bin/bash
# Visible train-slice evaluation. Mirrors scripts/evaluate.sh but writes
# scoring/scores_train.json and uses eval/train/.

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
  python eval/train/evaluate.py \
    --kind toy \
    --artifact-dir "$artifact_dir" \
    --scores scoring/scores_train.json \
    --summary "$summary_path" \
    --experiment-name "$experiment_name" \
    "$@"
}

run_synthetic() {
  local artifact_dir="$1"
  shift
  python eval/train/evaluate.py \
    --kind synthetic_driving \
    --artifact-dir "$artifact_dir" \
    --scores scoring/scores_train.json \
    --summary scoring/summary_synthetic_driving_train.json \
    --experiment-name goal_conditioned_controllability \
    "$@"
}

case "$EVAL_KIND" in
  synthetic_driving)
    run_synthetic "$ARTIFACT_DIR" ${OMEGA_EVAL_APPEND:+--append}
    ;;
  toy)
    run_toy "$ARTIFACT_DIR" "${OMEGA_EXPERIMENT_NAME:-appendix_toy_manifold_guidance}" \
      scoring/summary_toy_train.json ${OMEGA_EVAL_APPEND:+--append}
    ;;
  toy_left)
    run_toy "$ARTIFACT_DIR" appendix_toy_manifold_guidance_left \
      scoring/summary_toy_left_train.json ${OMEGA_EVAL_APPEND:+--append}
    ;;
  all)
    run_toy "${OMEGA_TOY_ARTIFACT_DIR:-outputs/toy}" appendix_toy_manifold_guidance \
      scoring/summary_toy_train.json
    run_toy "${OMEGA_TOY_LEFT_ARTIFACT_DIR:-outputs/toy_left}" appendix_toy_manifold_guidance_left \
      scoring/summary_toy_left_train.json --append
    run_synthetic "${OMEGA_SYNTHETIC_ARTIFACT_DIR:-outputs/synthetic_driving}" --append
    ;;
  *)
    echo "unknown OMEGA_EVAL_KIND: $EVAL_KIND" >&2
    exit 2
    ;;
esac
