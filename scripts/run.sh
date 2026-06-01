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

export OMEGA_TRAIN_STEPS="${OMEGA_TRAIN_STEPS:-4000}"
export OMEGA_SAMPLES="${OMEGA_SAMPLES:-4096}"
export OMEGA_DIFFUSION_STEPS="${OMEGA_DIFFUSION_STEPS:-100}"

bash scripts/reproduce.sh
python validate.py --compare
