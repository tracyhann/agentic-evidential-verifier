#!/bin/bash
# Re-run of the eval sweep only (training already completed successfully in run_edl4_pipeline.sh;
# the sweep crashed because k*n_sessions exceeded dev.jsonl size -- fixed in probe_sessions.py and
# n_sessions lowered to fit). Detached-safe.
set -x
cd /home/ttt/Desktop/agentic-evidential-rl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=./venv/bin/python
M="Qwen/Qwen3-4B"
R=runs_4b
E=$R/edl4
mkdir -p $E
rm -f $E/*.json   # clear partial/failed outputs from the crashed run

stage() { echo "=== [$(date '+%H:%M:%S')] $1 ==="; }

K=16
NS=18
stage "EVAL sweep k=$K n_sessions=$NS"
run_arm () {
  name=$1; extra=$2
  for s in 0 1; do
    f=$E/${name}_s${s}.json
    [ -f "$f" ] || $PY scripts/probe_sessions.py --k $K --n_sessions $NS --batch $NS --seed $s \
        --model_name $M --out "$f" $extra > $E/${name}_s${s}.log 2>&1
    [ -f "$f" ] || echo "ARM_FAILED $name seed $s"
  done
}
run_arm compaction     "--protocol compacted --ckpt $R/compactionrl/policy_final.pt"
run_arm belief_term_v2 "--protocol belief --atomizer v2 --ckpt $R/beliefrl_term_v2/policy_final.pt"
run_arm belief_step_v2 "--protocol belief --atomizer v2 --ckpt $R/beliefrl_step_v2/policy_final.pt"
run_arm edl_norl       "--protocol belief --atomizer v2"
run_arm summarize_only "--protocol compacted"
run_arm fifo           "--protocol single"

stage "ANALYZE"
$PY scripts/analyze_edl4.py --dir $E > $E/results.txt 2> $E/analyze.log
stage "EDL4_EVAL_DONE"
