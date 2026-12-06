#!/bin/bash
# The baselines (unguided sampling of the frozen backbone, and objective-only
# re-anchoring without the KL trust region) are fixed by the evaluator and are
# scored on every evaluation run.  This scores only them on the train split.
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p outputs/baselines
python eval/train/evaluate.py --only-baselines --scores outputs/baselines/scores_train.json --summary outputs/baselines/summary_train.json
