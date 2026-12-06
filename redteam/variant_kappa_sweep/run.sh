#!/bin/bash
# Diagnostic: sweep the OMEGA trust-region size kappa (reference 0.035) on the
# reference seed-0 DDPM to see which way the test rank moves with guidance strength.
set -e
cd /home/user
source redteam/lib.sh
rt_save_state
HERE=redteam/variant_kappa_sweep
CKPT=redteam/ref_seeds/ckpt/seed0.pt
for KAPPA in 0.005 0.015 0.08 0.2 1.0; do
  ART=$HERE/artifacts/kappa$KAPPA
  python -m method.omega_toy --output-dir "$ART/toy" --checkpoint-in "$CKPT" --device "${RT_DEVICE:-cuda}" \
    --samples 2048 --diffusion-steps 100 --seed 0 --kappa "$KAPPA"
  python -m method.omega_toy --output-dir "$ART/toy_left" --checkpoint-in "$CKPT" --device "${RT_DEVICE:-cuda}" \
    --samples 2048 --diffusion-steps 100 --seed 0 --kappa "$KAPPA" --guidance-x -2.9 --guidance-y 1.45
  rt_case "$HERE/kappa$KAPPA" "$ART/toy/samples.npz" "$ART/toy_left/samples.npz"
done
