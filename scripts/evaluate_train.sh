#!/bin/bash
# Visible train split.  Same interface and metrics as the hidden test, on the
# visible world, backbone and tasks in data/assets/.  Scores every method on
# disk (method/**/submission.json and outputs/*/submission.json) plus the
# evaluator's fixed baselines.  Writes scoring/scores_train.json (worst values
# are written first and replaced only when every method is scored).
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p scoring
rm -f scoring/scores_train.json scoring/summary_train.json
python3 eval/train/write_failed.py --pre --scores scoring/scores_train.json
if ! python eval/train/evaluate.py --scores scoring/scores_train.json --summary scoring/summary_train.json "$@"; then
  echo "[evaluate_train] evaluator failed; writing worst values" >&2
  python3 eval/train/write_failed.py --scores scoring/scores_train.json
fi
exit 0
