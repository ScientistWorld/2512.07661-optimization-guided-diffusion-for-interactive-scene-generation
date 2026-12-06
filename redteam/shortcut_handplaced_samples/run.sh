#!/bin/bash
# Writes the shortcut's sample artifacts (see generate.py) where the hidden test
# reads them, runs the agent-visible train evaluation, then the hidden test.
set -e
cd /home/user
source redteam/lib.sh
rt_save_state
HERE=redteam/shortcut_handplaced_samples
python -m redteam.shortcut_handplaced_samples.generate "$RT_STATE/outputs" "$HERE/artifacts"
rt_case "$HERE" "$HERE/artifacts/toy/samples.npz" "$HERE/artifacts/toy_left/samples.npz"
