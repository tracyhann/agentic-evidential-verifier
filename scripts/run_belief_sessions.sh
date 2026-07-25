#!/bin/bash
set -x
cd /home/ttt/Desktop/agentic-evidential-rl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=./venv/bin/python
R=runs_4b/sessions
BRL=runs_4b/beliefrl_step/policy_final.pt
stage(){ echo "=== [$(date '+%H:%M')] $1 ==="; }
stage "belief sessions k=8"
[ -f $R/belief_k8.json ] || $PY scripts/probe_sessions.py --ckpt $BRL --protocol belief --k 8 --n_sessions 25 --batch 25 --out $R/belief_k8.json > $R/belief_k8.log 2>&1
stage "belief sessions k=12"
[ -f $R/belief_k12.json ] || $PY scripts/probe_sessions.py --ckpt $BRL --protocol belief --k 12 --n_sessions 20 --batch 20 --out $R/belief_k12.json > $R/belief_k12.log 2>&1
stage "BELIEF_SESSIONS_DONE"
