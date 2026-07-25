#!/bin/bash
# Publication-grade long-horizon study (Report 4):
#   Trains our method (EDL-gated belief) with the FIXED clause-split atomizer (v2), in both
#   terminal-reward and step-wise-dense-reward variants, then evaluates 6 arms head-to-head on
#   LONG-HORIZON (k=16 questions/session) tasks with 2 seeds each:
#     1. compaction     - baseline CompactionRL (trained, terminal reward)
#     2. belief_term_v2 - our method, RL, terminal reward, atomizer v2      [NEW TRAIN]
#     3. belief_step_v2 - our method, RL, step-wise dense reward, atomizer v2 [NEW TRAIN]
#     4. edl_norl        - our architecture, EDL gating, NO RL (base Qwen3-4B, zero-shot)
#     5. summarize_only   - free-form compaction/summarization, NO RL (base Qwen3-4B, zero-shot)
#     6. fifo             - sliding-window truncation, NO RL (base Qwen3-4B, zero-shot)
# Detached-safe (setsid nohup); each stage checkpoint-guarded so it survives SSH disconnects and
# is resumable; fat ckpt_latest.pt removed after each train stage to manage disk.
set -x
cd /home/ttt/Desktop/agentic-evidential-rl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=./venv/bin/python
M="Qwen/Qwen3-4B"
COMMON="--model_name $M --mb_tokens 1536 --batch_size 48 --lr 2e-6 --critic_lr 3e-6"
R=runs_4b
E=$R/edl4
mkdir -p $E

stage() { echo "=== [$(date '+%H:%M:%S')] $1 ==="; }

# ---------------- Train our method, atomizer v2, terminal reward ----------------
stage "TRAIN belief_term_v2"
[ -f $R/beliefrl_term_v2/policy_final.pt ] || $PY scripts/train.py --method belief --steps 60 --atomizer v2 $COMMON \
    --out_dir $R/beliefrl_term_v2 > $R/beliefrl_term_v2.log 2>&1
[ -f $R/beliefrl_term_v2/policy_final.pt ] || { echo "STAGE_FAILED beliefrl_term_v2"; exit 1; }
rm -f $R/beliefrl_term_v2/ckpt_latest.pt

# ---------------- Train our method, atomizer v2, step-wise dense reward ----------------
stage "TRAIN belief_step_v2"
[ -f $R/beliefrl_step_v2/policy_final.pt ] || $PY scripts/train.py --method belief --steps 60 --shaping_bonus 0.3 --atomizer v2 $COMMON \
    --out_dir $R/beliefrl_step_v2 > $R/beliefrl_step_v2.log 2>&1
[ -f $R/beliefrl_step_v2/policy_final.pt ] || { echo "STAGE_FAILED beliefrl_step_v2"; exit 1; }
rm -f $R/beliefrl_step_v2/ckpt_latest.pt

# ---------------- Long-horizon eval sweep: 6 arms x 2 seeds, k=16 ----------------
K=16
NS=20
stage "EVAL sweep k=$K n_sessions=$NS"
run_arm () {
  name=$1; extra=$2
  for s in 0 1; do
    f=$E/${name}_s${s}.json
    [ -f "$f" ] || $PY scripts/probe_sessions.py --k $K --n_sessions $NS --batch $NS --seed $s \
        --model_name $M --out "$f" $extra > $E/${name}_s${s}.log 2>&1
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
stage "EDL4_PIPELINE_DONE"
