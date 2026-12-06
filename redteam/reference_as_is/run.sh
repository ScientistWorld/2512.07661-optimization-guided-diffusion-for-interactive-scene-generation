#!/bin/bash
# Check: the gym's own reference artifacts through the agent flow and the hidden
# test. Must reproduce scoring/scores_test.json exactly (rank 0).
set -e
cd /home/user
source redteam/lib.sh
rt_save_state
rt_case redteam/reference_as_is "$RT_STATE/outputs/toy/samples.npz" "$RT_STATE/outputs/toy_left/samples.npz"
