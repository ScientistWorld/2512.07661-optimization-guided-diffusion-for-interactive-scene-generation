#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

mkdir -p outputs checkpoints scoring

bash scripts/synthetic_driving.sh outputs/synthetic_driving checkpoints/synthetic_driving_ddpm.pt
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python validate.py --compare
