#!/bin/bash
# Evidential answer-gate eval: belief_soft + answer_gate vs belief_soft (no gate) vs uncapped compaction, k=16.
set -x
cd /home/ttt/Desktop/agentic-evidential-rl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=./venv/bin/python
M="Qwen/Qwen3-4B"; R=runs_4b; E=$R/edl4
st(){ echo "=== [$(date '+%H:%M:%S')] $1 ==="; }
for s in 0 1; do
  f=$E/belief_soft_gate_s${s}.json
  st "belief_soft+gate s$s"
  [ -f "$f" ] || $PY scripts/probe_sessions.py --k 16 --n_sessions 18 --batch 18 --seed $s \
      --model_name $M --protocol belief --belief_soft --answer_gate \
      --ckpt $R/beliefrl_term_v2/policy_final.pt --out "$f" > $E/belief_soft_gate_s${s}.log 2>&1
  [ -f "$f" ] || echo "FAILED s$s"
done
st "ANSWERGATE_DONE"
