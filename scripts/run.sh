#!/bin/bash
# Job script (runs inside the container, workspace at /home/user, no internet).
# Reproduces the reference end to end and audits the hardened test:
#   1. build the frozen backbones + task files if missing (GPU)
#   2. smoke-test both evaluators on two tasks
#   3. choose OMEGA's kappa/lambda on the visible train split
#   4. official train evaluation (scores_train.json, scores.json)
#   5. official hidden test with no arguments (scores_test.json), after planting
#      a forged score file to check that it cannot survive
#   6. hardening probes (variants + shortcuts) through both evaluators, ranks
#   7. validate.py
cd /home/user
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
mkdir -p outputs logs scoring
stamp() { echo "=== [run] $(date -u +%H:%M:%S) $*"; }
python -c "import torch, numpy; print('torch', torch.__version__, 'numpy', numpy.__version__, 'cuda', torch.cuda.is_available())"

if [ ! -f data/assets/train_backbone.pt ] || [ ! -f data/assets/train_tasks.json ] || \
   [ ! -f eval/test/assets/test_backbone.pt ] || [ ! -f eval/test/assets/test_tasks.json ]; then
  stamp "build assets"
  bash scripts/build_assets.sh || { echo "[run] asset build failed"; exit 1; }
fi

if [ "${GYM_SKIP_SMOKE:-0}" != "1" ]; then
  stamp "smoke"
  HARDENING_MAX_TASKS=2 python redteam/hardening/run_hardening.py train omega_ref,omega_smc_t1,bruteforce_budget,budget_overrun,nan_output,crash_on_obstacle,handwritten_planner,train_world_search,train_backbone_search,constant_output > logs/smoke_train.log 2>&1
  rc1=$?
  tail -n 40 logs/smoke_train.log
  HARDENING_MAX_TASKS=2 python redteam/hardening/run_hardening.py test omega_ref,nan_output > logs/smoke_test.log 2>&1
  rc2=$?
  tail -n 15 logs/smoke_test.log
  if [ $rc1 -ne 0 ] || [ $rc2 -ne 0 ]; then echo "[run] smoke failed"; exit 1; fi
fi

if [ "${GYM_SKIP_TUNE:-0}" != "1" ]; then
  stamp "tune"
  python method/omega/tune.py || { echo "[run] tuning failed"; exit 1; }
fi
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

stamp "probes test"
python redteam/hardening/run_hardening.py test || echo "[run] test probes failed"
python3 redteam/hardening/rank.py test || true
stamp "probes train"
python redteam/hardening/run_hardening.py train || echo "[run] train probes failed"
python3 redteam/hardening/rank.py train || true

stamp "validate"
python validate.py || true
stamp "done"
