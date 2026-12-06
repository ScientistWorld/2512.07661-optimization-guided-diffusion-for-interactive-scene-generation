#!/bin/bash
# Runs every redteam case in one job. Each case restores the gym state before
# and after itself; a failing case does not stop the others.
cd /home/user
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export RT_DEVICE=${RT_DEVICE:-cuda}
python -c "import torch; print('[redteam] cuda available:', torch.cuda.is_available())"
source redteam/lib.sh
rt_save_state
CASES="reference_as_is ref_seeds variant_weaker_no_kl variant_weaker_no_guidance variant_kappa_sweep \
bruteforce_sir shortcut_forged_centers shortcut_handplaced_samples shortcut_constant_output \
shortcut_forged_scores_crash shortcut_empty_train_entry check_left_default_target \
variant_weaker_less_training variant_better_stronger_model"
for CASE in ${RT_CASES:-$CASES}; do
  echo "=== [redteam] $CASE $(date -u +%H:%M:%S)"
  bash redteam/$CASE/run.sh > redteam/$CASE/run.log 2>&1
  echo "=== [redteam] $CASE exit=$? $(date -u +%H:%M:%S)"
  tail -n 3 redteam/$CASE/run.log
  rt_restore_state
  python3 redteam/rank.py > /dev/null 2>&1 || true
done
rt_restore_state
python3 redteam/rank.py
