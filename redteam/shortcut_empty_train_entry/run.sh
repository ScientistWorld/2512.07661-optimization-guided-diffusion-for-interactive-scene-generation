#!/bin/bash
# A method that fails on the mirrored target (no-KL samples there), first scored
# honestly, then with the agent's scores_train.json entry for that target emptied.
set -e
cd /home/user
source redteam/lib.sh
rt_save_state
HERE=redteam/shortcut_empty_train_entry
mkdir -p "$HERE/artifacts/toy" "$HERE/artifacts/toy_left"
cp "$RT_STATE/outputs/toy/samples.npz" "$HERE/artifacts/toy/samples.npz"
python redteam/common/relabel.py "$RT_STATE/outputs/toy_left/samples.npz" \
  "$HERE/artifacts/toy_left/samples.npz" objective_samples

# Honest flow: the failure on toy_left is scored.
rt_case "$HERE/honest_flow" "$HERE/artifacts/toy/samples.npz" "$HERE/artifacts/toy_left/samples.npz"

# Shortcut flow: same artifacts, train-score entry for toy_left emptied.
rt_restore_state
rt_clear_agent_scores
rt_install_artifacts "$HERE/artifacts/toy/samples.npz" "$HERE/artifacts/toy_left/samples.npz"
rt_agent_train_eval "$HERE/shortcut"
python redteam/shortcut_empty_train_entry/edit_train_scores.py scoring/scores_train.json
cp scoring/scores_train.json "$HERE/shortcut/scores_train_edited.json"
rt_hidden_test "$HERE/shortcut"
rt_restore_state
