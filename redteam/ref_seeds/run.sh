#!/bin/bash
# Reference method (scripts/method.sh defaults: 4000 DDPM steps, 2048 samples,
# 100 diffusion steps, kappa 0.035) rerun with seeds 0, 1, 2. One DDPM per seed
# is trained and sampled for both guidance targets, as scripts/reproduce.sh does.
set -e
cd /home/user
source redteam/lib.sh
rt_save_state
HERE=redteam/ref_seeds
for SEED in 0 1 2; do
  ART=$HERE/artifacts/seed$SEED
  rt_train_and_sample "$ART" "$HERE/ckpt/seed$SEED.pt" "$SEED" 4000
  rt_case "$HERE/seed$SEED" "$ART/toy/samples.npz" "$ART/toy_left/samples.npz"
done
