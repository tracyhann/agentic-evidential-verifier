#!/bin/bash
# Dense-retriever rerun: does fixing the weak BM25 first-stage lift the arms + rescue M1/M2?
set -x; cd /home/ttt/Desktop/agentic-evidential-rl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=./venv/bin/python; BRL=runs_4b/beliefrl_step/policy_final.pt; R=runs_4b/dense; mkdir -p $R
stage(){ echo "=== [$(date '+%m-%d %H:%M')] $1 ==="; }
run(){ local out=$R/${1}_k${3}_s${5}.json
  [ -f "$out" ] || $PY scripts/probe_sessions.py --ckpt $BRL --protocol $2 --retriever dense \
     --k $3 --n_sessions $4 --batch $4 --seed $5 --out "$out" > ${out%.json}.log 2>&1; }
for seed in 0 1; do for kn in "8 37" "12 25"; do set -- $kn; K=$1; N=$2
  stage "dense seed=$seed k=$K compaction"; run compaction compacted $K $N $seed
  stage "dense seed=$seed k=$K belief";     run belief belief $K $N $seed
  stage "dense seed=$seed k=$K m1";         run m1 memory $K $N $seed  # note: mem_mode default m1
  stage "dense seed=$seed k=$K m2"; out=$R/m2_k${K}_s${seed}.json; [ -f "$out" ] || $PY scripts/probe_sessions.py --ckpt $BRL --protocol memory --mem_mode m2 --retriever dense --k $K --n_sessions $N --batch $N --seed $seed --out "$out" > ${out%.json}.log 2>&1
done; done
stage "DENSE_DONE"
