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

export OMEGA_DRIVING_TRAIN_STEPS="${OMEGA_DRIVING_TRAIN_STEPS:-6000}"
export OMEGA_DRIVING_SAMPLES="${OMEGA_DRIVING_SAMPLES:-1024}"
export OMEGA_DRIVING_DIFFUSION_STEPS="${OMEGA_DRIVING_DIFFUSION_STEPS:-96}"

bash scripts/synthetic_driving.sh outputs/synthetic_driving checkpoints/synthetic_driving_ddpm.pt
python validate.py --compare
