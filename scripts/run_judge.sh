#!/bin/bash
set -x; cd /home/ttt/Desktop/agentic-evidential-rl
mkdir -p runs_4b/judge
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=./venv/bin/python
st(){ echo "=== [$(date '+%H:%M')] $1 ==="; }
for arm in compaction belief m2; do for k in 8 12; do for s in 0 1; do
  f=runs_4b/judge/${arm}_k${k}_s${s}.jsonl
  st "capture $arm k$k s$s"
  [ -f "$f" ] || $PY scripts/judge_rerun.py --mode capture --arm $arm --k $k --seed $s >> runs_4b/judge/capture.log 2>&1
done; done; done
st "JUDGE"
$PY scripts/judge_rerun.py --mode judge > runs_4b/judge/results.txt 2>> runs_4b/judge/judge.log
st "JUDGE_DONE"
