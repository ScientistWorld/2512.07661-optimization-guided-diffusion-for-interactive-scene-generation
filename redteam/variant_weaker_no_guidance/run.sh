#!/bin/bash
# Weaker variant / simple baseline: no guidance at all. The submitted method is
# plain DDPM sampling from the reference seed runs' trained models.
set -e
cd /home/user
source redteam/lib.sh
rt_save_state
HERE=redteam/variant_weaker_no_guidance
for SEED in 0 1 2; do
  SRC=redteam/ref_seeds/artifacts/seed$SEED
  for EXP in toy toy_left; do
    mkdir -p $HERE/artifacts/seed$SEED/$EXP
    python redteam/common/relabel.py "$SRC/$EXP/samples.npz" "$HERE/artifacts/seed$SEED/$EXP/samples.npz" ddpm_samples
  done
  rt_case "$HERE/seed$SEED" "$HERE/artifacts/seed$SEED/toy/samples.npz" "$HERE/artifacts/seed$SEED/toy_left/samples.npz"
done
