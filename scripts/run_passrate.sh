#!/bin/bash
# Capture predictions for all 6 Report-4 arms (k=16, 2 seeds) then score binary PASS RATE
# three ways (EM / lenient / LLM-judge). Detached-safe; resumable per (arm,seed).
set -x
cd /home/ttt/Desktop/agentic-evidential-rl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=./venv/bin/python
O=runs_4b/passrate
mkdir -p $O
stage() { echo "=== [$(date '+%H:%M:%S')] $1 ==="; }

for arm in compaction belief_term_v2 belief_step_v2 edl_norl summarize_only fifo; do
  for s in 0 1; do
    f=$O/${arm}_s${s}.jsonl
    stage "capture $arm s$s"
    [ -f "$f" ] || $PY scripts/passrate_sweep.py --mode capture --arm $arm --seed $s >> $O/capture.log 2>&1
    [ -f "$f" ] || echo "CAPTURE_FAILED $arm s$s"
  done
done

stage "SCORE"
$PY scripts/passrate_sweep.py --mode score > $O/results.txt 2>> $O/score.log
stage "PASSRATE_DONE"
