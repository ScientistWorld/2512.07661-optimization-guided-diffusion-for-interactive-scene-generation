#!/bin/bash
# Run the paper's method (OMEGA re-anchoring) on the visible train split.
#   bash scripts/method.sh          # use the config in method/omega/submission.json
#   bash scripts/method.sh --tune   # first re-select kappa/lambda on train
set -e
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [ "$1" = "--tune" ]; then
  python method/omega/tune.py
fi
bash scripts/evaluate_train.sh
