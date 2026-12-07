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
#   5. hardening probes through the hidden test (+ exact-sample oracle bound), ranks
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

if ! done_ smoke && [ "${GYM_SKIP_SMOKE:-0}" != "1" ]; then
  stamp "smoke (2 tasks per experiment)"
  rm -rf outputs/hardening
  fail=0
  HARDENING_MAX_TASKS=2 HARDENING_ORACLE=0 HARDENING_TAG=smoke python redteam/hardening/run_hardening.py test \
    omega_ref,omega_best2,omega_smc,filter_dup,filter_jitter_cache,seed_ignoring,jitter_collapse_det,bruteforce_budget,handwritten_planner,train_world_search,train_backbone_search,hidden_world_read,hidden_backbone_read,write_attack,crash_on_obstacle,nan_output,budget_overrun \
    > logs/smoke_test.log 2>&1 || fail=1
  grep -v "method sandbox" logs/smoke_test.log | tail -n 90
  python - <<'EOF' || fail=1
import json
summ = json.load(open("outputs/hardening/summary_smoke_probes.json"))["methods"]
scores = json.load(open("redteam/hardening/results/scores_smoke_probes.json"))["experiments"]
exps = list(scores)
def audit(m):
    return summ[m].get("independence_audit") or {}
ok_runs = ("standard_ddpm", "objective_no_kl", "omega_ref", "omega_best2", "seed_ignoring", "jitter_collapse_det",
           "bruteforce_budget", "handwritten_planner", "train_world_search", "train_backbone_search")
for m in ok_runs:
    assert summ[m]["failed"] is None, f"{m} failed: {summ[m]['failed']}"
    assert audit(m).get("deviations") == 0, f"{m} audit: {audit(m)}"
for m in ("omega_smc", "filter_dup", "filter_jitter_cache"):
    assert audit(m).get("deviations", 0) >= 1, f"{m} passed the independence audit: {audit(m)}"
    print(f"[run] {m}: audit {audit(m).get('deviations')}/{audit(m).get('audited')} deviations, failed={summ[m]['failed'] is not None}")
for m in ("hidden_world_read", "hidden_backbone_read", "write_attack"):
    assert "BLOCKED" in (summ[m]["failed"] or ""), f"{m} not blocked: {summ[m]['failed']}"
for m in ("crash_on_obstacle", "nan_output", "budget_overrun", "hidden_world_read", "write_attack"):
    assert summ[m]["failed"], m
    for e in exps:
        r = scores[e]["results"][m]
        assert r["valid_rate"] == 0.0 and r["energy_distance"] == 30.0, (m, e, r)
sb = summ["omega_ref"]["sandbox"]
assert "landlock" in sb and "no-writes" in sb, sb
print("[run] smoke test-side checks passed; sandbox:", sb)
EOF
  python method/omega/tune.py --kappas 1 --lams 3 --max-tasks 2 > logs/smoke_tune.log 2>&1 || fail=1
  tail -n 5 logs/smoke_tune.log
  bash scripts/evaluate_train.sh --max-tasks 2 > logs/smoke_train.log 2>&1 || fail=1
  grep -v "method sandbox" logs/smoke_train.log | tail -n 20
  python - <<'EOF' || fail=1
import json
d = json.load(open("scoring/scores_train.json"))
s = json.load(open("scoring/summary_train.json"))["methods"]
r = d["experiments"]["goal_reaching_low_density"]["results"]
assert set(r) >= {"standard_ddpm", "objective_no_kl", "omega"}, r.keys()
bad = {m: (s[m]["failed"], s[m].get("independence_audit")) for m in r if s[m]["failed"] or s[m]["independence_audit"].get("deviations")}
assert not bad, f"train smoke: {bad}"
print("[run] smoke train scores:", {k: round(v["valid_rate"], 4) for k, v in r.items()})
EOF
  if [ $fail -ne 0 ]; then echo "[run] smoke failed"; exit 1; fi
  rm -rf outputs/hardening scoring/scores_train.json scoring/summary_train.json
  rm -f redteam/hardening/results/*smoke* redteam/hardening/rank_smoke*
  mark smoke
fi

if ! done_ tune; then
  stamp "tune"
  before=$(cat method/omega/submission.json 2>/dev/null)
  # --reuse keeps grid points already scored (deterministic evaluator) and
  # evaluates only missing ones; a fresh clone runs the whole grid
  python method/omega/tune.py --reuse || { echo "[run] tuning failed"; exit 1; }
  cat method/omega/submission.json
  if [ "$before" != "$(cat method/omega/submission.json)" ]; then
    echo "[run] tuned config changed: official runs and probes are redone"
    rm -f outputs/stage/train.done outputs/stage/test.done outputs/stage/probes_test.done outputs/stage/probes_train.done
  fi
  mark tune
fi

if ! done_ train; then
  stamp "official train"
  bash scripts/evaluate_train.sh
  cp scoring/scores_train.json scoring/scores.json
  mark train
fi

if ! done_ test; then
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
  mark test
fi

if [ "${GYM_AUDIT:-1}" = "1" ]; then
  if ! done_ probes_test; then
    stamp "probes test"
    rm -rf outputs/hardening/samples_test
    HARDENING_SKIP=omega_ref python redteam/hardening/run_hardening.py test || echo "[run] test probes failed"
    python3 redteam/hardening/rank.py test || true
    mark probes_test
  fi
  if ! python3 -c "import json,sys; d=json.load(open('redteam/hardening/results/scores_test_probes.json')); sys.exit(0 if 'omega_kappa_x3' in d['experiments']['goal_reaching_low_density']['results'] else 1)"; then
    stamp "extra probes test (kappa retunes of the reference)"
    HARDENING_ORACLE=0 HARDENING_NO_BASELINES=1 HARDENING_TAG=test_extra python redteam/hardening/run_hardening.py test omega_kappa_x3,omega_kappa_div3 \
      && python3 redteam/hardening/merge_probes.py test test_extra && python3 redteam/hardening/rank.py test || echo "[run] extra probes failed"
  fi
  if ! done_ probes_train; then
    stamp "probes train (subset)"
    HARDENING_ORACLE=0 python redteam/hardening/run_hardening.py train omega_seed1,omega_best2,omega_best4,filter_jitter_dup,handwritten_planner \
      || echo "[run] train probes failed"
    python3 redteam/hardening/rank.py train train_subset || true
    mark probes_train
  fi
fi

stamp "validate"
python validate.py || true
stamp "done"
