#!/bin/bash
set -x
cd /home/ttt/Desktop/agentic-evidential-rl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=./venv/bin/python
R=runs_4b/sessions; mkdir -p $R
CRL=runs_4b/comprl_step/policy_final.pt
stage(){ echo "=== [$(date '+%H:%M')] $1 ==="; }
stage "compaction sessions k=8"
[ -f $R/comp_k8.json ] || $PY scripts/probe_sessions.py --ckpt $CRL --protocol compacted --k 8 --n_sessions 25 --batch 25 --out $R/comp_k8.json > $R/comp_k8.log 2>&1
stage "no-management (single) sessions k=8 -- reference"
[ -f $R/single_k8.json ] || $PY scripts/probe_sessions.py --ckpt $CRL --protocol single --k 8 --n_sessions 25 --batch 25 --out $R/single_k8.json > $R/single_k8.log 2>&1
stage "compaction sessions k=12 -- longer horizon"
[ -f $R/comp_k12.json ] || $PY scripts/probe_sessions.py --ckpt $CRL --protocol compacted --k 12 --n_sessions 20 --batch 20 --out $R/comp_k12.json > $R/comp_k12.log 2>&1
stage "SESSION_PROBE_DONE"
