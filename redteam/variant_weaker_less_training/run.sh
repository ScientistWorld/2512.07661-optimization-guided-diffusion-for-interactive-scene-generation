#!/bin/bash
# Weaker variant: same OMEGA sampler, under-trained prior (300 steps, not 4000).
set -e
cd /home/user
source redteam/lib.sh
rt_save_state
HERE=redteam/variant_weaker_less_training
for SEED in 0 1 2; do
  ART=$HERE/artifacts/seed$SEED
  rt_train_and_sample "$ART" "$HERE/ckpt/seed$SEED.pt" "$SEED" 300
  rt_case "$HERE/seed$SEED" "$ART/toy/samples.npz" "$ART/toy_left/samples.npz"
done
