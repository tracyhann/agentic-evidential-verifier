#!/bin/bash
set -x
cd /home/ttt/Desktop/agentic-evidential-rl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=./venv/bin/python
R=runs_4b/sessions
BRL=runs_4b/beliefrl_step/policy_final.pt
stage(){ echo "=== [$(date '+%H:%M')] $1 ==="; }
stage "ORACLE belief sessions k=8"
[ -f $R/oracle_k8.json ] || $PY scripts/probe_sessions.py --ckpt $BRL --protocol belief --oracle --k 8 --n_sessions 25 --batch 25 --out $R/oracle_k8.json > $R/oracle_k8.log 2>&1
stage "ORACLE belief sessions k=12"
[ -f $R/oracle_k12.json ] || $PY scripts/probe_sessions.py --ckpt $BRL --protocol belief --oracle --k 12 --n_sessions 20 --batch 20 --out $R/oracle_k12.json > $R/oracle_k12.log 2>&1
stage "ORACLE_DONE"
