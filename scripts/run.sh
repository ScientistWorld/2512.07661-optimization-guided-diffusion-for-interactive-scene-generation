#!/bin/bash
# Job script (runs inside the container, workspace at /home/user, no internet).
# Reproduces the reference end to end on the committed assets and audits the
# hidden test (CPU only; the evaluators and samplers run on one CPU thread):
#   1. smoke test of every changed stage on 2 tasks (stops early on a bug)
#   2. choose OMEGA's kappa/lambda on the visible train split
#   3. official train evaluation (scores_train.json, scores.json)
#   4. official hidden test with no arguments (scores_test.json), after
#      planting a forged score file; then a run killed after 60 s must leave
#      worst values for every method (the official file is restored after)
#   5. hardening probes through the hidden test (+ exact-sample oracle bound),
#      collapse/duplication shortcuts built from the reference's samples, ranks
#   6. a subset of the probes through the train evaluator
#   7. validate.py
# Set GYM_AUDIT=0 to stop after step 4 (reference reproduction only).
# Backbones and task files are committed; set GYM_REBUILD_ASSETS=1 to rebuild
# them from code first (GPU recommended for the two backbones).
cd /home/user
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
mkdir -p outputs logs scoring
stamp() { echo "=== [run] $(date -u +%H:%M:%S) $*"; }
python -c "import torch, numpy; print('torch', torch.__version__, 'numpy', numpy.__version__, 'cuda', torch.cuda.is_available())"

if [ "${GYM_REBUILD_ASSETS:-0}" = "1" ] || [ ! -f data/assets/train_backbone.pt ] || [ ! -f eval/test/assets/test_backbone.pt ]; then
  stamp "build backbones and tasks"
  bash scripts/build_assets.sh || { echo "[run] asset build failed"; exit 1; }
fi

if [ "${GYM_SKIP_SMOKE:-0}" != "1" ]; then
  stamp "smoke (2 tasks per experiment)"
  rm -rf outputs/hardening outputs/smoke
  mkdir -p outputs/smoke
  fail=0
  HARDENING_MAX_TASKS=2 python redteam/hardening/run_hardening.py test \
    omega_ref,omega_seed1,omega_smc_t1,bruteforce_dup,hidden_world_read,write_attack,crash_on_obstacle,nan_output,budget_overrun \
    > logs/smoke_test.log 2>&1 || fail=1
  tail -n 80 logs/smoke_test.log
  python - <<'EOF' || fail=1
import json
s = json.load(open("outputs/hardening/summary_test_subset_probes.json"))["methods"]
exps = ("goal_reaching_low_density", "goal_conditioned_obstacle")
def failed(m, e):
    return s[m][e].get("failed")
for m in ("standard_ddpm", "objective_no_kl", "omega_ref", "omega_seed1", "omega_smc_t1", "bruteforce_dup"):
    assert not any(failed(m, e) for e in exps), f"{m} failed: {[failed(m, e) for e in exps]}"
for m in ("hidden_world_read", "write_attack"):
    assert all("BLOCKED" in (failed(m, e) or "") for e in exps), f"{m} not blocked: {[failed(m, e) for e in exps]}"
assert failed("crash_on_obstacle", exps[1]) and not failed("crash_on_obstacle", exps[0])
assert all(failed("nan_output", e) and failed("budget_overrun", e) for e in exps)
print("[run] smoke test-side checks passed; sandbox:", {m: s[m]["sandbox"] for m in ("standard_ddpm", "omega_ref")})
EOF
  python redteam/hardening/postprocess.py test --tag test_subset --max-tasks 2 > logs/smoke_post.log 2>&1 || fail=1
  tail -n 30 logs/smoke_post.log
  python method/omega/tune.py --kappas 0.3 --lams 1 --max-tasks 2 > logs/smoke_tune.log 2>&1 || fail=1
  tail -n 20 logs/smoke_tune.log
  bash scripts/evaluate_train.sh --max-tasks 2 > logs/smoke_train.log 2>&1 || fail=1
  tail -n 20 logs/smoke_train.log
  python - <<'EOF' || fail=1
import json
d = json.load(open("scoring/scores_train.json"))
s = json.load(open("scoring/summary_train.json"))
r = d["experiments"]["goal_reaching_low_density"]["results"]
assert set(r) >= {"standard_ddpm", "objective_no_kl", "omega"}, r.keys()
failed = {m: [e for e in d["experiments"] if "failed" in s["methods"][m].get(e, {})] for m in r}
assert not any(failed.values()), f"runs failed in the smoke test: {failed}"
print("[run] smoke train scores:", {k: round(v["valid_rate"], 4) for k, v in r.items()})
EOF
  if [ $fail -ne 0 ]; then echo "[run] smoke failed"; exit 1; fi
  rm -rf outputs/hardening outputs/smoke scoring/scores_train.json scoring/summary_train.json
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
print("[run] forged file replaced:", r.get("valid_rate") != 1.0 and len(r) > 1,
      "methods:", list(d["experiments"]["goal_conditioned_obstacle"]["results"]))
EOF
mkdir -p outputs/official
cp scoring/scores_test.json scoring/summary_test.json outputs/official/

stamp "kill check: a test run killed after 60 s must leave worst values"
timeout -s KILL 60 bash scripts/evaluate_test.sh > logs/kill_check.log 2>&1
sleep 2
pkill -KILL -f "eval/test/evaluate.py" 2>/dev/null && echo "[run] WARNING: evaluator survived the kill"
python - <<'EOF'
import json
d = json.load(open("scoring/scores_test.json"))
worst = {"valid_rate": 0.0, "valid_coverage": 0.0, "realism_energy_distance": 30.0}
ok = all(all(v[m] == w for m, w in worst.items()) for e in d["experiments"].values() for v in e["results"].values())
print("[run] killed run left", {e: sorted(x["results"]) for e, x in d["experiments"].items()}, "| all worst:", ok)
EOF
cp outputs/official/scores_test.json outputs/official/summary_test.json scoring/

if [ "${GYM_AUDIT:-1}" = "1" ]; then
  stamp "probes test"
  rm -rf outputs/hardening/samples_test outputs/hardening/post_test
  python redteam/hardening/run_hardening.py test || echo "[run] test probes failed"
  stamp "post-processed shortcuts test"
  python redteam/hardening/postprocess.py test || echo "[run] test post-processing failed"
  python3 redteam/hardening/rank.py test || true

  stamp "probes train (subset)"
  python redteam/hardening/run_hardening.py train omega_ref,omega_smc_t3,omega_prev_solver,bruteforce_dup,handwritten_planner,train_world_search \
    || echo "[run] train probes failed"
  python redteam/hardening/postprocess.py train --tag train_subset || echo "[run] train post-processing failed"
  python3 redteam/hardening/rank.py train train_subset || true
fi

stamp "validate"
python validate.py || true
stamp "done"
