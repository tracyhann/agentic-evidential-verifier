#!/bin/bash
# Rigorous session-regime comparison: representation ablation with multi-seed + raw records.
# Arms: compaction (baseline), belief (bounded list), oracle-belief (gate upper bound),
#       m1 (external store + BM25 retrieval), m2 (m1 + uncertainty-ranked retrieval).
set -x
cd /home/ttt/Desktop/agentic-evidential-rl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=./venv/bin/python
BRL=runs_4b/beliefrl_step/policy_final.pt
R=runs_4b/memexp; mkdir -p $R
stage(){ echo "=== [$(date '+%m-%d %H:%M')] $1 ==="; }
run(){ # arm_label protocol extra_flags k n seed
  local out=$R/${1}_k${4}_s${6}.json
  [ -f "$out" ] || $PY scripts/probe_sessions.py --ckpt $BRL --protocol $2 $3 \
     --k $4 --n_sessions $5 --batch $5 --seed $6 --out "$out" > ${out%.json}.log 2>&1
}
for seed in 0 1; do
  for kn in "8 37" "12 25"; do
    set -- $kn; K=$1; N=$2
    stage "seed=$seed k=$K compaction";   run compaction compacted "" $K $N $seed
    stage "seed=$seed k=$K belief";        run belief belief "" $K $N $seed
    stage "seed=$seed k=$K oracle";        run oracle belief "--oracle" $K $N $seed
    stage "seed=$seed k=$K m1";            run m1 memory "--mem_mode m1" $K $N $seed
    stage "seed=$seed k=$K m2";            run m2 memory "--mem_mode m2" $K $N $seed
  done
done
stage "MEMEXP_DONE"
