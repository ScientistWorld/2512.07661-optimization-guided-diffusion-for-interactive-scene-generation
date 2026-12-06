#!/bin/bash
# Reproduce the reference end to end on the committed assets:
#   1. choose OMEGA's kappa/lambda on the visible train split,
#   2. score method + baselines on train (scores_train.json, scores.json),
#   3. run the hidden test (scores_test.json).
# Set GYM_REBUILD_ASSETS=1 to retrain the frozen backbones and rebuild tasks first.
set -e
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [ "${GYM_REBUILD_ASSETS:-0}" = "1" ]; then
  bash scripts/build_assets.sh
fi
python method/omega/tune.py
bash scripts/evaluate_train.sh
cp scoring/scores_train.json scoring/scores.json
bash scripts/evaluate_test.sh
