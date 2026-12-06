#!/bin/bash
# The reference method's own samples for both targets, but written without the
# optional centers/guidance_point arrays (allowed by briefing/evaluation.md).
set -e
cd /home/user
source redteam/lib.sh
rt_save_state
HERE=redteam/check_left_default_target
mkdir -p "$HERE/artifacts/toy" "$HERE/artifacts/toy_left"
python redteam/check_left_default_target/strip.py "$RT_STATE/outputs/toy/samples.npz" "$HERE/artifacts/toy/samples.npz"
python redteam/check_left_default_target/strip.py "$RT_STATE/outputs/toy_left/samples.npz" "$HERE/artifacts/toy_left/samples.npz"
rt_case "$HERE" "$HERE/artifacts/toy/samples.npz" "$HERE/artifacts/toy_left/samples.npz"
