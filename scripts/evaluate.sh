#!/bin/bash
# Standard evaluation entry point: scores every method on disk on the visible
# train split and writes scoring/scores.json (same content as
# scripts/evaluate_train.sh, which writes scoring/scores_train.json).
# Uses only eval/ and data/; never imports method/.
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p scoring
rm -f scoring/scores.json
python3 eval/train/write_failed.py --pre --scores scoring/scores.json
if ! python eval/train/evaluate.py --scores scoring/scores.json --summary scoring/summary_train.json "$@"; then
  python3 eval/train/write_failed.py --scores scoring/scores.json
fi
