#!/bin/bash
# Beat-baseline Phase 1 (eval-only, ready): #4 dense retrieval + #1 hybrid (summary+store).
set -x
cd /home/ttt/Desktop/agentic-evidential-rl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=./venv/bin/python; M="Qwen/Qwen3-4B"; R=runs_4b; E=$R/edl4
st(){ echo "=== [$(date '+%H:%M:%S')] $1 ==="; }
run(){ name=$1; shift; for s in 0 1; do f=$E/${name}_s${s}.json; st "$name s$s";
  [ -f "$f" ] || $PY scripts/probe_sessions.py --k 16 --n_sessions 18 --batch 18 --seed $s \
    --model_name $M --out "$f" "$@" > $E/${name}_s${s}.log 2>&1; [ -f "$f" ] || echo "FAIL $name s$s"; done; }
# #4 dense
run belief_soft_dense --protocol belief --belief_soft --retriever dense --ckpt $R/beliefrl_term_v2/policy_final.pt
run compaction_dense  --protocol compacted --retriever dense --max_compactions 100 --ckpt $R/compactionrl/policy_final.pt
# #1 hybrid (bm25, comparable to existing baselines)
run hybrid_bm25 --protocol hybrid --ckpt $R/beliefrl_term_v2/policy_final.pt
st "BEAT_P1_DONE"
