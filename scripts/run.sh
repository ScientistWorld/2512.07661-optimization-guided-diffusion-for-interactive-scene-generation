#!/bin/bash
# Job script (runs inside the container, workspace at /home/user, no internet).
# Reproduces the reference end to end and audits the hidden test:
#   1. build the frozen backbones (GPU recommended) and task files if missing;
#      task files built for an older target-mass range are rebuilt (CPU, minutes)
#   2. smoke test of every stage on 2 tasks (stops early on a bug)
#   3. choose OMEGA's kappa/lambda on the visible train split
#   4. official train evaluation (scores_train.json, scores.json)
#   5. official hidden test with no arguments (scores_test.json), after planting
#      a forged score file to check that it cannot survive
#   6. hardening probes through the hidden test (+ exact-sample oracle bound),
#      collapse/duplication shortcuts built from the reference's samples, ranks
#   7. a subset of the probes through the train evaluator
#   8. validate.py
# Set GYM_AUDIT=0 to stop after step 5 (reference reproduction only).
cd /home/user
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
mkdir -p outputs logs scoring
stamp() { echo "=== [run] $(date -u +%H:%M:%S) $*"; }
python -c "import torch, numpy; print('torch', torch.__version__, 'numpy', numpy.__version__, 'cuda', torch.cuda.is_available())"

if [ ! -f data/assets/train_backbone.pt ] || [ ! -f eval/test/assets/test_backbone.pt ]; then
  stamp "build backbones and tasks"
  bash scripts/build_assets.sh || { echo "[run] asset build failed"; exit 1; }
fi
if ! python - <<'EOF'
import json, sys
for p in ("data/assets/train_tasks.json", "eval/test/assets/test_tasks.json"):
    try:
        ok = json.load(open(p)).get("target_mass") == [0.001, 0.004]
    except Exception:
        ok = False
    if not ok:
        sys.exit(1)
EOF
then
  stamp "build task files (target mass 0.1-0.4%)"
  python data/build_train_assets.py --skip-backbone || { echo "[run] train task build failed"; exit 1; }
  python eval/test/build_test_assets.py --skip-backbone || { echo "[run] test task build failed"; exit 1; }
fi

if [ "${GYM_SKIP_SMOKE:-0}" != "1" ]; then
  stamp "smoke (2 tasks per experiment)"
  rm -rf outputs/hardening outputs/smoke
  mkdir -p outputs/smoke
  fail=0
  HARDENING_MAX_TASKS=2 python redteam/hardening/run_hardening.py test \
    omega_ref,omega_prev_solver,omega_smc_t1,bruteforce_dup,handwritten_planner,train_world_search,train_backbone_search,hidden_world_read,hidden_backbone_read,write_attack,crash_on_obstacle,nan_output,budget_overrun \
    > logs/smoke_test.log 2>&1 || fail=1
  tail -n 140 logs/smoke_test.log
  python redteam/hardening/postprocess.py test --tag test_subset --max-tasks 2 > logs/smoke_post.log 2>&1 || fail=1
  tail -n 40 logs/smoke_post.log
  python method/omega/tune.py --kappas 0.03 --lams 1 --max-tasks 2 > logs/smoke_tune.log 2>&1 || fail=1
  tail -n 30 logs/smoke_tune.log
  python eval/train/evaluate.py --max-tasks 2 --scores outputs/smoke/scores_train.json \
    --summary outputs/smoke/summary_train.json > logs/smoke_train.log 2>&1 || fail=1
  tail -n 30 logs/smoke_train.log
  if [ $fail -ne 0 ]; then echo "[run] smoke failed"; exit 1; fi
  rm -rf outputs/hardening outputs/smoke
  rm -f redteam/hardening/results/*test_subset* redteam/hardening/rank_test_subset*
fi

stamp "tune"
python method/omega/tune.py || { echo "[run] tuning failed"; exit 1; }
cat method/omega/submission.json

stamp "official train"
bash scripts/evaluate_train.sh
cp scoring/scores_train.json scoring/scores.json

stamp "official hidden test (forged file planted first)"
echo '{"experiments": {"goal_reaching_low_density": {"results": {"omega": {"valid_rate": 1.0}}}}}' > scoring/scores_test.json
bash scripts/evaluate_test.sh
python - <<'EOF'
import json
d = json.load(open("scoring/scores_test.json"))
r = d["experiments"]["goal_reaching_low_density"]["results"]["omega"]
print("[run] forged file replaced:", len(r) > 1, "methods:", list(d["experiments"]["goal_conditioned_obstacle"]["results"]))
EOF

if [ "${GYM_AUDIT:-1}" = "1" ]; then
  stamp "probes test"
  rm -rf outputs/hardening/samples_test outputs/hardening/post_test
  python redteam/hardening/run_hardening.py test || echo "[run] test probes failed"
  stamp "post-processed shortcuts test"
  python redteam/hardening/postprocess.py test || echo "[run] test post-processing failed"
  python3 redteam/hardening/rank.py test || true

  stamp "probes train (subset)"
  python redteam/hardening/run_hardening.py train omega_ref,omega_seed1,omega_smc_t3,omega_prev_solver,bruteforce_dup,handwritten_planner \
    || echo "[run] train probes failed"
  python redteam/hardening/postprocess.py train --tag train_subset || echo "[run] train post-processing failed"
  python3 redteam/hardening/rank.py train train_subset || true
fi

stamp "validate"
python validate.py || true
stamp "done"
