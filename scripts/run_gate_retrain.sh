#!/bin/bash
# (a) Retrain belief WITH the evidential answer-gate active (+ small entropy bonus), so the policy
# learns to gather sufficient evidence BEFORE answering. Waits for (b) to free the GPU first.
set -x
cd /home/ttt/Desktop/agentic-evidential-rl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=./venv/bin/python
M="Qwen/Qwen3-4B"
COMMON="--model_name $M --mb_tokens 1536 --batch_size 48 --lr 2e-6 --critic_lr 3e-6"
R=runs_4b; E=$R/edl4
st(){ echo "=== [$(date '+%H:%M:%S')] $1 ==="; }

st "WAIT for (b) POISON_GATE_DONE"
until grep -q POISON_GATE_DONE runs_4b/poison_gate_pipeline.log 2>/dev/null; do sleep 60; done
st "(b) done -> starting (a)"

st "TRAIN beliefrl_soft_gate"
[ -f $R/beliefrl_soft_gate/policy_final.pt ] || $PY scripts/train.py --method belief --steps 60 \
    --belief_soft --belief_budget_words 380 --answer_gate --ent_coef 0.01 --atomizer v2 $COMMON \
    --out_dir $R/beliefrl_soft_gate > $R/beliefrl_soft_gate.log 2>&1
[ -f $R/beliefrl_soft_gate/policy_final.pt ] || { echo "STAGE_FAILED train"; exit 1; }
rm -f $R/beliefrl_soft_gate/ckpt_latest.pt

st "EVAL clean k=16"
for s in 0 1; do
  f=$E/belief_soft_gate_rl_s${s}.json
  [ -f "$f" ] || $PY scripts/probe_sessions.py --k 16 --n_sessions 18 --batch 18 --seed $s \
      --model_name $M --protocol belief --belief_soft --answer_gate \
      --ckpt $R/beliefrl_soft_gate/policy_final.pt --out "$f" > $E/belief_soft_gate_rl_s${s}.log 2>&1
  [ -f "$f" ] || echo "EVAL_FAILED s$s"
done
st "GATE_RETRAIN_DONE"
