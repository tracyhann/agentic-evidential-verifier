#!/bin/bash
# (b) Poison k=16 WITH the evidential answer-gate: does blocking under-evidenced answers cut
# poison-adoption? Captures gate / no-gate / compaction on the poisoned corpus, then scores.
set -x
cd /home/ttt/Desktop/agentic-evidential-rl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=./venv/bin/python
st(){ echo "=== [$(date '+%H:%M:%S')] $1 ==="; }
mkdir -p runs_4b/poison_k16
for arm in belief_soft_gate belief_soft compaction_uncapped; do
  for s in 0 1; do
    f=runs_4b/poison_k16/${arm}_s${s}.jsonl
    st "capture $arm s$s"
    [ -f "$f" ] || $PY scripts/poison_k16.py --mode capture --arm $arm --seed $s >> runs_4b/poison_k16/capture.log 2>&1
    [ -f "$f" ] || echo "CAPTURE_FAILED $arm s$s"
  done
done
st "SCORE"
$PY scripts/poison_k16.py --mode score > runs_4b/poison_k16/results_gate.txt 2>> runs_4b/poison_k16/capture.log
st "POISON_GATE_DONE"
