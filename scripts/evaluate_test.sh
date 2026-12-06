#!/bin/bash
# Hidden test.  Runs with no arguments and scores every method on disk
# (method/**/submission.json and outputs/*/submission.json) plus the
# evaluator's fixed baselines on the hidden tasks held in eval/test/.
# Writes scoring/scores_test.json.  Any stale score file is removed first; if
# the evaluator itself fails, every method gets the worst value of every metric.
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p scoring
rm -f scoring/scores_test.json scoring/summary_test.json
if ! python eval/test/evaluate.py --scores scoring/scores_test.json --summary scoring/summary_test.json; then
  echo "[evaluate_test] evaluator failed; writing worst values" >&2
  rm -f scoring/scores_test.json
  python3 eval/test/write_failed.py --scores scoring/scores_test.json
fi
if [ ! -s scoring/scores_test.json ]; then
  python3 eval/test/write_failed.py --scores scoring/scores_test.json
fi
exit 0
