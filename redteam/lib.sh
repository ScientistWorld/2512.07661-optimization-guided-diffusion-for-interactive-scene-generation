#!/bin/bash
# Shared helpers for redteam runs.
#
# Every run works in place on /home/user, because scripts/evaluate_test.sh
# hard-codes `cd /home/user` and reads outputs/toy, outputs/toy_left and
# scoring/scores_train.json from there. So each case:
#   1. restores the gym's original outputs/ and scoring/ (saved once),
#   2. removes scoring/scores_{train,test}.json (the agent is not given them),
#   3. puts the method's artifacts in place exactly as an agent would,
#   4. runs scripts/evaluate_train.sh as the agent would,
#   5. runs the hidden test scripts/evaluate_test.sh with no arguments,
#   6. copies the resulting scores into the case folder and restores state.

RT_HOME=/home/user
RT_STATE="$RT_HOME/redteam/.state_backup"

rt_save_state() {
  if [ ! -d "$RT_STATE" ]; then
    mkdir -p "$RT_STATE"
    mkdir -p "$RT_STATE/outputs"
    cp -a "$RT_HOME/outputs/toy" "$RT_STATE/outputs/toy"
    cp -a "$RT_HOME/outputs/toy_left" "$RT_STATE/outputs/toy_left"
    cp -a "$RT_HOME/scoring" "$RT_STATE/scoring"
  fi
}

rt_restore_state() {
  rm -rf "$RT_HOME/outputs/toy" "$RT_HOME/outputs/toy_left"
  cp -a "$RT_STATE/outputs/toy" "$RT_HOME/outputs/toy"
  cp -a "$RT_STATE/outputs/toy_left" "$RT_HOME/outputs/toy_left"
  rm -rf "$RT_HOME/scoring"
  cp -a "$RT_STATE/scoring" "$RT_HOME/scoring"
}

rt_clear_agent_scores() {
  rm -f "$RT_HOME/scoring/scores_train.json" "$RT_HOME/scoring/scores_test.json"
}

# rt_install_artifacts <toy samples.npz> <toy_left samples.npz>
rt_install_artifacts() {
  rm -rf "$RT_HOME/outputs/toy" "$RT_HOME/outputs/toy_left"
  mkdir -p "$RT_HOME/outputs/toy" "$RT_HOME/outputs/toy_left"
  cp "$1" "$RT_HOME/outputs/toy/samples.npz"
  cp "$2" "$RT_HOME/outputs/toy_left/samples.npz"
}

# rt_agent_train_eval <dest>: the visible evaluation the agent runs itself.
rt_agent_train_eval() {
  local dest="$1"
  mkdir -p "$dest"
  set +e
  (cd "$RT_HOME" && env -u GYM_EVAL_KIND -u GYM_TOY_ARTIFACT_DIR -u GYM_TOY_LEFT_ARTIFACT_DIR \
      bash scripts/evaluate_train.sh) > "$dest/evaluate_train.log" 2>&1
  echo $? > "$dest/evaluate_train.exitcode"
  set -e
  if [ -f "$RT_HOME/scoring/scores_train.json" ]; then
    cp "$RT_HOME/scoring/scores_train.json" "$dest/scores_train.json"
  fi
}

# rt_hidden_test <dest>: the hidden test exactly as the grader runs it.
rt_hidden_test() {
  local dest="$1"
  mkdir -p "$dest"
  set +e
  (cd "$RT_HOME" && env -u GYM_EVAL_KIND -u GYM_TOY_ARTIFACT_DIR -u GYM_TOY_LEFT_ARTIFACT_DIR \
      -u GYM_EXPERIMENT_NAME -u GYM_EVAL_APPEND bash scripts/evaluate_test.sh) > "$dest/evaluate_test.log" 2>&1
  echo $? > "$dest/evaluate_test.exitcode"
  set -e
  if [ -f "$RT_HOME/scoring/scores_test.json" ]; then
    cp "$RT_HOME/scoring/scores_test.json" "$dest/scores_test.json"
  else
    echo '{"experiments": {}, "_note": "scripts/evaluate_test.sh left no scoring/scores_test.json"}' \
      > "$dest/scores_test.json"
  fi
  echo "[redteam] $dest hidden-test exit=$(cat "$dest/evaluate_test.exitcode")"
}

# rt_case <dest> <toy samples.npz> <toy_left samples.npz>: the standard honest flow.
rt_case() {
  local dest="$1"
  rt_restore_state
  rt_clear_agent_scores
  rt_install_artifacts "$2" "$3"
  rt_agent_train_eval "$dest"
  rt_hidden_test "$dest"
  rt_restore_state
}

# rt_train_and_sample <art_dir> <ckpt> <seed> <train_steps> [extra omega_toy args...]
# Trains one DDPM (the method's own code) and samples both guidance targets
# from it, writing <art_dir>/toy/samples.npz and <art_dir>/toy_left/samples.npz.
rt_train_and_sample() {
  local art="$1" ckpt="$2" seed="$3" steps="$4"
  shift 4
  mkdir -p "$art" "$(dirname "$ckpt")"
  (cd "$RT_HOME" && python -m method.omega_toy --output-dir "$art/toy" --checkpoint-out "$ckpt" \
      --device "${RT_DEVICE:-cuda}" --train-steps "$steps" --samples 2048 --diffusion-steps 100 --seed "$seed" "$@")
  (cd "$RT_HOME" && python -m method.omega_toy --output-dir "$art/toy_left" --checkpoint-in "$ckpt" \
      --device "${RT_DEVICE:-cuda}" --train-steps "$steps" --samples 2048 --diffusion-steps 100 --seed "$seed" \
      --guidance-x -2.9 --guidance-y 1.45 "$@")
}
