#!/bin/bash
# Retrain the EDL belief agent WITH the soft/dynamic representation (non-truncating atomizer +
# token-budget + value-per-token eviction), terminal reward. Then eval at k=16 (2 seeds) so the
# policy is in-distribution for variable-length claims. Detached; resumable; disk-managed.
set -x
cd /home/ttt/Desktop/agentic-evidential-rl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=./venv/bin/python
M="Qwen/Qwen3-4B"
COMMON="--model_name $M --mb_tokens 1536 --batch_size 48 --lr 2e-6 --critic_lr 3e-6"
R=runs_4b; E=$R/edl4
st(){ echo "=== [$(date '+%H:%M:%S')] $1 ==="; }

st "TRAIN beliefrl_soft"
[ -f $R/beliefrl_soft/policy_final.pt ] || $PY scripts/train.py --method belief --steps 60 --belief_soft --belief_budget_words 380 $COMMON \
    --out_dir $R/beliefrl_soft > $R/beliefrl_soft.log 2>&1
[ -f $R/beliefrl_soft/policy_final.pt ] || { echo "STAGE_FAILED beliefrl_soft"; exit 1; }
rm -f $R/beliefrl_soft/ckpt_latest.pt

st "EVAL beliefrl_soft k=16"
for s in 0 1; do
  f=$E/belief_soft_rl_s${s}.json
  [ -f "$f" ] || $PY scripts/probe_sessions.py --k 16 --n_sessions 18 --batch 18 --seed $s \
      --model_name $M --protocol belief --belief_soft --belief_budget_words 380 \
      --ckpt $R/beliefrl_soft/policy_final.pt --out "$f" > $E/belief_soft_rl_s${s}.log 2>&1
  [ -f "$f" ] || echo "EVAL_FAILED s$s"
done
st "SOFT_RETRAIN_DONE"
