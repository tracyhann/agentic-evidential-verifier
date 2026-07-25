#!/bin/bash
# Fairness ablation: re-run CompactionRL with an effectively-unlimited compaction budget
# (max_compactions=100/question = 1600/session, never exhausts) so its long-horizon abstention
# is NOT caused by hitting the compaction cap. Same k=16 seeded sessions as the main sweep.
set -x
cd /home/ttt/Desktop/agentic-evidential-rl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=./venv/bin/python
M="Qwen/Qwen3-4B"
E=runs_4b/edl4
st(){ echo "=== [$(date '+%H:%M:%S')] $1 ==="; }
for s in 0 1; do
  f=$E/compaction_uncapped_s${s}.json
  st "compaction_uncapped s$s"
  [ -f "$f" ] || $PY scripts/probe_sessions.py --k 16 --n_sessions 18 --batch 18 --seed $s \
      --model_name $M --protocol compacted --max_compactions 100 \
      --ckpt runs_4b/compactionrl/policy_final.pt --out "$f" > $E/compaction_uncapped_s${s}.log 2>&1
  [ -f "$f" ] || echo "FAILED s$s"
done
st "FAIR_DONE"
