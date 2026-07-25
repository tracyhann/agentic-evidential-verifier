#!/bin/bash
# Phase 1: eval-only sweep, hard env, 3 arms x 3 conditions on existing checkpoints.
set -x
cd /home/ttt/Desktop/agentic-evidential-rl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=./venv/bin/python
M="Qwen/Qwen3-4B"
HARD="--model_name $M --limit 200 --obs_word_floor 120 --max_turns 16"
R=runs_4b/phase1; mkdir -p $R
CRL=runs_4b/comprl_step/policy_final.pt
BRL=runs_4b/beliefrl_step/policy_final.pt
stage(){ echo "=== [$(date '+%m-%d %H:%M')] $1 ==="; }

# condition flags
CLEAN="--corpus data/corpus.jsonl"
POISON="--corpus data/corpus_poisoned.jsonl --poison_map data/poison_map.json"
NOISE="--corpus data/corpus_noise.jsonl"

for cond in clean poison noise; do
  case $cond in
    clean) C="$CLEAN";; poison) C="$POISON";; noise) C="$NOISE";;
  esac
  stage "compaction / $cond"
  [ -f $R/comp_$cond.json ] || $PY scripts/evaluate.py $HARD $C --ckpt $CRL --protocol compacted --out $R/comp_$cond.json > $R/comp_$cond.log 2>&1
  stage "belief / $cond"
  [ -f $R/belief_$cond.json ] || $PY scripts/evaluate.py $HARD $C --ckpt $BRL --protocol belief --out $R/belief_$cond.json > $R/belief_$cond.log 2>&1
  stage "robust / $cond"
  [ -f $R/robust_$cond.json ] || $PY scripts/evaluate.py $HARD $C --ckpt $BRL --protocol robust --out $R/robust_$cond.json > $R/robust_$cond.log 2>&1
done
stage "PHASE1_DONE"
