#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -e

cd /home/user

mkdir -p outputs checkpoints scoring

rm -f scoring/scores.json
bash scripts/method.sh outputs/toy checkpoints/toy_ddpm.pt

OMEGA_EXPERIMENT_NAME=appendix_toy_manifold_guidance_left \
OMEGA_EVAL_APPEND=1 \
  bash scripts/method.sh outputs/toy_left checkpoints/toy_left_ddpm.pt \
    --guidance-x -2.9 --guidance-y 1.45

bash scripts/synthetic_driving.sh outputs/synthetic_driving checkpoints/synthetic_driving_ddpm.pt
