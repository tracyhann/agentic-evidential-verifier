#!/bin/bash
# Poisoned-corpus robustness: does EDL gated admission resist contamination that
# free-form compaction absorbs? Evaluation-only (no retraining) on already-trained arms.
set -x
cd /home/ttt/Desktop/agentic-evidential-rl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=./venv/bin/python
M="Qwen/Qwen3-4B"
P="--model_name $M --limit 200 --corpus data/corpus_poisoned.jsonl --poison_map data/poison_map.json"
R=runs_4b
stage(){ echo "=== [$(date '+%H:%M:%S')] $1 ==="; }

stage "P1 E1prime CompactionRL+stepwise on POISON"
[ -f $R/poison_comprl_step.json ] || $PY scripts/evaluate.py $P --ckpt $R/comprl_step/policy_final.pt \
    --protocol compacted --out $R/poison_comprl_step.json > $R/poison_comprl_step.log 2>&1
stage "P2 E3 EDL-BeliefRL+stepwise on POISON"
[ -f $R/poison_beliefrl_step.json ] || $PY scripts/evaluate.py $P --ckpt $R/beliefrl_step/policy_final.pt \
    --protocol belief --out $R/poison_beliefrl_step.json > $R/poison_beliefrl_step.log 2>&1
stage "P3 base compaction on POISON (reference)"
[ -f $R/poison_base_compacted.json ] || $PY scripts/evaluate.py $P \
    --protocol compacted --out $R/poison_base_compacted.json > $R/poison_base_compacted.log 2>&1
stage "P4 base EDL gating on POISON (reference)"
[ -f $R/poison_base_belief.json ] || $PY scripts/evaluate.py $P \
    --protocol belief --out $R/poison_base_belief.json > $R/poison_base_belief.log 2>&1
stage "POISON_DONE"
