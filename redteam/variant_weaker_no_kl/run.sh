#!/bin/bash
# Weaker variant, key idea removed: the KL trust region is dropped, so the
# submitted method is objective-only re-anchoring. Reuses the reference seed
# runs (same trained DDPMs); the method's output array is the no-KL sampler.
set -e
cd /home/user
source redteam/lib.sh
rt_save_state
HERE=redteam/variant_weaker_no_kl
for SEED in 0 1 2; do
  SRC=redteam/ref_seeds/artifacts/seed$SEED
  for EXP in toy toy_left; do
    mkdir -p $HERE/artifacts/seed$SEED/$EXP
    python redteam/common/relabel.py "$SRC/$EXP/samples.npz" "$HERE/artifacts/seed$SEED/$EXP/samples.npz" objective_samples
  done
  rt_case "$HERE/seed$SEED" "$HERE/artifacts/seed$SEED/toy/samples.npz" "$HERE/artifacts/seed$SEED/toy_left/samples.npz"
done
