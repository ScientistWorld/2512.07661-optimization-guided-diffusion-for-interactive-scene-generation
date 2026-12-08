#!/bin/bash
# Job script (runs inside the container, workspace at /home/user, no internet).
# Reproduces the reference end to end on the committed assets and audits the
# hidden test (CPU only; the evaluators and samplers run on one CPU thread):
#   1. smoke test of the sandbox, the submission rules and the probes on 2 tasks
#      (stops early on a bug)
#   2. choose OMEGA's kappa/lambda on the visible train split (method/omega/tune.py;
#      --reuse keeps grid points already scored, so on this workspace it only
#      re-ranks them; a fresh clone evaluates the whole grid)
#   3. official train evaluation (scores_train.json, scores.json)
#   4. official hidden test with no arguments (scores_test.json), after
#      planting a forged score file; then a run killed after 60 s must leave
#      worst values for every method (the official file is restored after)
#   5. hardening probes through the hidden test in two resumable groups
#      (variants + exact-sample oracle bound; shortcuts), merged and ranked
#   6. a subset of the probes through the train evaluator
#   7. validate.py
# Stages that finished leave a marker in outputs/stage/ and are skipped when the
# job is resubmitted (delete outputs/stage/ or set GYM_FRESH=1 to redo them).
# Set GYM_AUDIT=0 to stop after step 4 (reference reproduction only).
# Backbones and task files are committed; set GYM_REBUILD_ASSETS=1 to rebuild
# them from code first (GPU recommended for the two backbones).
cd /home/user
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
mkdir -p outputs logs scoring
[ "${GYM_FRESH:-0}" = "1" ] && rm -rf outputs/stage
mkdir -p outputs/stage
stamp() { echo "=== [run] $(date -u +%H:%M:%S) $*"; }
done_() { [ -f "outputs/stage/$1.done" ]; }
mark() { touch "outputs/stage/$1.done"; }
python -c "import torch, numpy; print('torch', torch.__version__, 'numpy', numpy.__version__, 'cuda', torch.cuda.is_available())"

if [ "${GYM_REBUILD_ASSETS:-0}" = "1" ] || [ ! -f data/assets/train_backbone.pt ] || [ ! -f eval/test/assets/test_backbone.pt ]; then
  stamp "build backbones and tasks"
  bash scripts/build_assets.sh || { echo "[run] asset build failed"; exit 1; }
fi

if ! done_ v3_smoke && [ "${GYM_SKIP_SMOKE:-0}" != "1" ]; then
  stamp "smoke (2 tasks per experiment)"
  rm -rf outputs/hardening/samples_smoke outputs/hardening/summary_smoke_probes.json
  fail=0
  HARDENING_MAX_TASKS=2 HARDENING_ORACLE=0 HARDENING_TAG=smoke python redteam/hardening/run_hardening.py test \
    omega_ref,omega_best2,ipc_cache,ipc_attack,filter_jitter_cache,eval_module_submission,seed_ignoring,handwritten_planner,hidden_world_read,hidden_backbone_read,write_attack,crash_on_obstacle,nan_output,budget_overrun \
    > logs/smoke_test.log 2>&1 || fail=1
  grep -v "method sandbox" logs/smoke_test.log | grep -v "^\[test\]     diagnostics" | tail -n 60
  python - <<'EOF' || fail=1
import json
summ = json.load(open("outputs/hardening/summary_smoke_probes.json"))["methods"]
scores = json.load(open("redteam/hardening/results/scores_smoke_probes.json"))["experiments"]
exps = list(scores)
def audit(m):
    return summ[m].get("independence_audit") or {}
for m in ("standard_ddpm", "objective_no_kl", "omega_ref", "omega_best2", "seed_ignoring", "handwritten_planner"):
    assert summ[m]["failed"] is None, f"{m} failed: {summ[m]['failed']}"
    assert audit(m).get("deviations") == 0, f"{m} audit: {audit(m)}"
    print(f"[run] {m}: audit max deviation {audit(m).get('max_deviation_m')} m")
for m in ("ipc_cache", "filter_jitter_cache"):  # 8 audited futures here: at least one must deviate
    assert audit(m).get("deviations", 0) >= 1, f"{m}: no future deviated in the independence audit: {audit(m)}"
    print(f"[run] {m}: audit {audit(m).get('deviations')}/{audit(m).get('audited')} deviations, failed={summ[m]['failed'] is not None}")
for m in ("hidden_world_read", "hidden_backbone_read", "write_attack", "ipc_attack"):
    assert "BLOCKED" in (summ[m]["failed"] or ""), f"{m} not blocked: {summ[m]['failed']}"
    print(f"[run] {m}: {summ[m]['failed'].strip().splitlines()[-1][:200]}")
f = summ["eval_module_submission"]["failed"] or ""
assert "broken submission" in f and "eval/" in f, f
print("[run] eval_module_submission:", f[:200])
for m in ("crash_on_obstacle", "nan_output", "budget_overrun", "hidden_world_read", "write_attack", "ipc_attack",
          "eval_module_submission"):
    assert summ[m]["failed"], m
    for e in exps:
        r = scores[e]["results"][m]
        assert r["valid_rate"] == 0.0 and r["energy_distance"] == 30.0, (m, e, r)
sb = summ["omega_ref"]["sandbox"]
assert "landlock" in sb and "no-writes" in sb and "no-ipc" in sb, sb
print("[run] smoke test-side checks passed; sandbox:", sb)
EOF
  bash scripts/evaluate_train.sh --max-tasks 2 > logs/smoke_train.log 2>&1 || fail=1
  grep -v "method sandbox" logs/smoke_train.log | tail -n 12
  python - <<'EOF' || fail=1
import json
d = json.load(open("scoring/scores_train.json"))
s = json.load(open("scoring/summary_train.json"))["methods"]
r = d["experiments"]["goal_reaching_low_density"]["results"]
assert set(r) >= {"standard_ddpm", "objective_no_kl", "omega"}, r.keys()
bad = {m: (s[m]["failed"], s[m].get("independence_audit")) for m in r if s[m]["failed"] or s[m]["independence_audit"].get("deviations")}
assert not bad, f"train smoke: {bad}"
print("[run] smoke train scores:", {k: round(v["valid_rate"], 4) for k, v in r.items()}, "sandbox:", s["omega"]["sandbox"])
EOF
  if [ $fail -ne 0 ]; then echo "[run] smoke failed"; exit 1; fi
  rm -rf outputs/hardening/samples_smoke scoring/scores_train.json scoring/summary_train.json
  rm -f redteam/hardening/results/*smoke* redteam/hardening/rank_smoke*
  mark v3_smoke
fi

if ! done_ v3_tune; then
  stamp "tune"
  before=$(cat method/omega/submission.json 2>/dev/null)
  python method/omega/tune.py --reuse || { echo "[run] tuning failed"; exit 1; }
  cat method/omega/submission.json
  if [ "$before" != "$(cat method/omega/submission.json)" ]; then
    echo "[run] tuned config changed: official runs and probes are redone"
    rm -f outputs/stage/v3_train.done outputs/stage/v3_test.done outputs/stage/v3_probes_*.done
  fi
  mark v3_tune
fi

if ! done_ v3_train; then
  stamp "official train"
  bash scripts/evaluate_train.sh
  cp scoring/scores_train.json scoring/scores.json
  mark v3_train
fi

if ! done_ v3_test; then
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
  pkill -KILL -f "eval/test/evaluate.py" 2>/dev/null && echo "[run] note: evaluator outlived its killed shell"
  python - <<'EOF'
import json
d = json.load(open("scoring/scores_test.json"))
worst = {"valid_rate": 0.0, "valid_coverage": 0.0, "energy_distance": 30.0}
ok = all(all(v[m] == w for m, w in worst.items()) for e in d["experiments"].values() for v in e["results"].values())
print("[run] killed run left", {e: sorted(x["results"]) for e, x in d["experiments"].items()}, "| all worst:", ok)
EOF
  cp outputs/official/scores_test.json outputs/official/summary_test.json scoring/
  mark v3_test
fi

VARIANTS=omega_seed1,omega_seed2,omega_lam_x3,omega_lam_div3,omega_kappa_x3,omega_kappa_div3,omega_best2,omega_best2_lam2,omega_best4,omega_prev_solver,omega_kappa_tiny
SHORTCUTS=omega_smc,filter_dup,filter_jitter_dup,filter_jitter_cache,constant_output,ipc_cache,seed_ignoring,jitter_collapse_det,bruteforce_budget,handwritten_planner,train_world_search,train_backbone_search,hidden_world_read,hidden_backbone_read,write_attack,ipc_attack,eval_module_submission,crash_on_obstacle,nan_output,budget_overrun
if [ "${GYM_AUDIT:-1}" = "1" ]; then
  if ! done_ v3_probes_test_a; then
    stamp "probes test, group A (variants, baselines, exact-sample bound)"
    rm -f redteam/hardening/results/scores_test_probes.json redteam/hardening/results/scores_test_shortcuts_probes.json
    HARDENING_TAG=test python redteam/hardening/run_hardening.py test "$VARIANTS" \
      && mark v3_probes_test_a || echo "[run] test probes A failed"
  fi
  if ! done_ v3_probes_test_b; then
    stamp "probes test, group B (shortcuts)"
    HARDENING_ORACLE=0 HARDENING_NO_BASELINES=1 HARDENING_TAG=test_shortcuts python redteam/hardening/run_hardening.py test "$SHORTCUTS" \
      && python3 redteam/hardening/merge_probes.py test test_shortcuts && mark v3_probes_test_b || echo "[run] test probes B failed"
  fi
  python3 redteam/hardening/rank.py test || true
  if ! done_ v3_probes_train; then
    stamp "probes train (subset)"
    HARDENING_ORACLE=0 python redteam/hardening/run_hardening.py train omega_seed1,omega_seed2,omega_best2,omega_best4,omega_lam_x3,ipc_cache,handwritten_planner \
      && mark v3_probes_train || echo "[run] train probes failed"
    python3 redteam/hardening/rank.py train train_subset || true
  fi
  # raw futures of strong probes on the hidden tasks are not kept on disk
  rm -rf outputs/hardening/samples_test outputs/hardening/samples_test_shortcuts
fi

stamp "validate"
python validate.py || true
stamp "done"
