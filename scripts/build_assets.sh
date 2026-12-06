#!/bin/bash
# Rebuild the frozen backbones and task instances from code (deterministic
# seeds).  The results are committed, so this is only needed to regenerate
# them.  Needs a GPU for reasonable speed (~10-20 min).
#   data/assets/       visible train backbone + train tasks
#   eval/test/assets/  hidden test backbone + hidden test tasks
set -e
cd "$(dirname "$0")/.."
python data/build_train_assets.py "$@"
python eval/test/build_test_assets.py "$@"
