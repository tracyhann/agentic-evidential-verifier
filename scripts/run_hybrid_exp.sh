#!/bin/bash
set -x; cd /home/ttt/Desktop/agentic-evidential-rl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=./venv/bin/python; BRL=runs_4b/beliefrl_step/policy_final.pt; R=runs_4b/memexp
for seed in 0 1; do for kn in "8 37" "12 25"; do set -- $kn
  out=$R/hybrid_k${1}_s${seed}.json
  [ -f "$out" ] || $PY scripts/probe_sessions.py --ckpt $BRL --protocol hybrid --k $1 --n_sessions $2 --batch $2 --seed $seed --out "$out" > ${out%.json}.log 2>&1
done; done
echo "=== [$(date)] HYBRID_DONE ==="
