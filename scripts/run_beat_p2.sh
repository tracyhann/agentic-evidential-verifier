#!/bin/bash
# Beat-baseline Phase 2 (waits for Phase 1 to free the GPU): #2 derived beliefs (eval) + #3 session
# training (smoke-gated, then full train + eval). Detached; disk-managed.
set -x
cd /home/ttt/Desktop/agentic-evidential-rl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=./venv/bin/python; M="Qwen/Qwen3-4B"
COMMON="--model_name $M --mb_tokens 1536 --batch_size 48 --lr 2e-6 --critic_lr 3e-6"
R=runs_4b; E=$R/edl4
st(){ echo "=== [$(date '+%H:%M:%S')] $1 ==="; }

st "WAIT for Phase 1 (BEAT_P1_DONE)"
until grep -q BEAT_P1_DONE runs_4b/beat_p1.log 2>/dev/null; do sleep 60; done
st "Phase 1 done -> Phase 2"

# ---- #2 derived beliefs (eval-only, on fixed ckpt) ----
for s in 0 1; do
  f=$E/belief_soft_derived_s${s}.json
  st "#2 derived s$s"
  [ -f "$f" ] || $PY scripts/probe_sessions.py --k 16 --n_sessions 18 --batch 18 --seed $s \
      --model_name $M --protocol belief --belief_soft --derived_beliefs \
      --ckpt $R/beliefrl_term_v2/policy_final.pt --out "$f" > $E/belief_soft_derived_s${s}.log 2>&1
  [ -f "$f" ] || echo "FAIL #2 s$s"
done

# ---- #3 session-regime training (smoke-gated) ----
st "#3 SMOKE session-train engine"
if $PY scripts/smoke_session_train.py > $R/session_train_smoke.log 2>&1 && grep -q SMOKE_OK $R/session_train_smoke.log; then
  st "#3 SMOKE passed -> full train"
  [ -f $R/beliefrl_session/policy_final.pt ] || $PY scripts/train.py --method belief --steps 60 \
      --belief_soft --belief_budget_words 380 --session_train --session_k 8 --atomizer v2 $COMMON \
      --out_dir $R/beliefrl_session > $R/beliefrl_session.log 2>&1
  if [ -f $R/beliefrl_session/policy_final.pt ]; then
    rm -f $R/beliefrl_session/ckpt_latest.pt
    for s in 0 1; do
      f=$E/belief_session_rl_s${s}.json
      st "#3 eval s$s"
      [ -f "$f" ] || $PY scripts/probe_sessions.py --k 16 --n_sessions 18 --batch 18 --seed $s \
          --model_name $M --protocol belief --belief_soft \
          --ckpt $R/beliefrl_session/policy_final.pt --out "$f" > $E/belief_session_rl_s${s}.log 2>&1
    done
  else
    echo "STAGE_FAILED #3 train"
  fi
else
  st "#3 SMOKE FAILED -> skipping session training (see session_train_smoke.log)"
fi
st "BEAT_P2_DONE"
