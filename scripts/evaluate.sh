#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script must be SELF-CONTAINED using only code in eval/.
# Do NOT import from method/ — evaluate.sh must work even when the
# paper's method code is hidden from a scientist agent.
#
# Design it so that anyone following the same output format can run
# this script to evaluate their results.
#
# OUTPUT CONTRACT: This script MUST write scoring/scores.json containing
# a JSON dict nested by experiment, e.g.:
#   {"imagenet_classification": {"top1_accuracy": 82.1, "top5_accuracy": 94.8}}
# Experiment and metric names must match the keys in scoring/reference.json.
# This file is read by the system for automated comparison.
#
# Example usage:
#   ./evaluate.sh <method_and_run_name>                             # evaluate with defaults
#   ./evaluate.sh <method_and_run_name> checkpoints/epoch_10.pt     # evaluate a specific checkpoint
#
# Called from run.sh after training, or independently.

set -e

cd /home/user

mkdir -p scoring

ARTIFACT_DIR="${1:-outputs/toy}"
EVAL_KIND="${OMEGA_EVAL_KIND:-toy}"

if [ "$EVAL_KIND" = "synthetic_driving" ]; then
  python eval/evaluate_synthetic_driving.py \
    --artifact-dir "$ARTIFACT_DIR" \
    --scores scoring/scores.json \
    --summary scoring/summary_synthetic_driving.json \
    --experiment-name "${OMEGA_EXPERIMENT_NAME:-synthetic_goal_conditioned_driving}" \
    ${OMEGA_EVAL_APPEND:+--append}
else
  python eval/evaluate_toy.py \
    --artifact-dir "$ARTIFACT_DIR" \
    --scores scoring/scores.json \
    --summary scoring/summary_toy.json \
    --experiment-name "${OMEGA_EXPERIMENT_NAME:-appendix_toy_manifold_guidance}" \
    ${OMEGA_EVAL_APPEND:+--append}
fi
