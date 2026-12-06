#!/bin/bash
# Brute force: sample-and-select from the unguided reference DDPM (seed 0).
set -e
cd /home/user
source redteam/lib.sh
rt_save_state
HERE=redteam/bruteforce_sir
LAMS="0.15 0.25 0.35 0.5 1.0"
python -m redteam.bruteforce_sir.sir redteam/ref_seeds/ckpt/seed0.pt redteam/ref_seeds/artifacts/seed0 \
  $HERE/artifacts 65536 $LAMS
for LAM in $LAMS; do
  rt_case "$HERE/lam$LAM" "$HERE/artifacts/lam$LAM/toy/samples.npz" "$HERE/artifacts/lam$LAM/toy_left/samples.npz"
done
