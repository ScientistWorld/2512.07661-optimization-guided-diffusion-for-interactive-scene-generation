#!/bin/bash
# Better variant: same OMEGA sampler and settings, but a stronger learned prior
# (hidden width 256 instead of 128, 16000 training steps instead of 4000).
set -e
cd /home/user
source redteam/lib.sh
rt_save_state
HERE=redteam/variant_better_stronger_model
for SEED in 0 1 2; do
  ART=$HERE/artifacts/seed$SEED
  rt_train_and_sample "$ART" "$HERE/ckpt/seed$SEED.pt" "$SEED" 16000 --hidden-dim 256
  rt_case "$HERE/seed$SEED" "$ART/toy/samples.npz" "$ART/toy_left/samples.npz"
done
