#!/bin/bash
# Eval-only: does the SOFT/dynamic belief representation (variable-length claims, no per-claim
# truncation, total token-budget with value-per-token eviction) beat the fixed 12-count + word-cap
# representation? Uses the existing belief_term_v2 checkpoint (trained with the FIXED atomizer, so
# this is a zero-shot representation swap -- a cheap signal; retrain if promising). k=16, 2 seeds.
set -x
cd /home/ttt/Desktop/agentic-evidential-rl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=./venv/bin/python
M="Qwen/Qwen3-4B"
E=runs_4b/edl4
CK=runs_4b/beliefrl_term_v2/policy_final.pt
st(){ echo "=== [$(date '+%H:%M:%S')] $1 ==="; }
for s in 0 1; do
  f=$E/belief_soft_s${s}.json
  st "belief_soft s$s"
  [ -f "$f" ] || $PY scripts/probe_sessions.py --k 16 --n_sessions 18 --batch 18 --seed $s \
      --model_name $M --protocol belief --belief_soft --belief_budget_words 380 \
      --ckpt $CK --out "$f" > $E/belief_soft_s${s}.log 2>&1
  [ -f "$f" ] || echo "FAILED s$s"
done
st "SOFT_EVAL_DONE"
