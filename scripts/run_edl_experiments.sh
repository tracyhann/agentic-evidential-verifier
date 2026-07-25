#!/bin/bash
# EDL-gated belief-state experiment battery on Qwen3-4B (single RTX 5090).
# Detached-safe; stages are resumable; fat checkpoints deleted after each arm's eval.
set -x
cd /home/ttt/Desktop/agentic-evidential-rl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=./venv/bin/python
M="Qwen/Qwen3-4B"
COMMON="--model_name $M --mb_tokens 1536 --batch_size 48 --lr 2e-6 --critic_lr 3e-6"
EV="--model_name $M --limit 200"
R=runs_4b
mkdir -p $R

stage() { echo "=== [$(date '+%H:%M:%S')] $1 ==="; }

# ---------------- E0: base evals (3 protocols) + E2a zero-shot gated ----------------
stage "E0 base evals"
[ -f $R/eval_base_single.json ]    || $PY scripts/evaluate.py $EV --protocol single    --out $R/eval_base_single.json    > $R/eval_base_single.log 2>&1
[ -f $R/eval_base_compacted.json ] || $PY scripts/evaluate.py $EV --protocol compacted --out $R/eval_base_compacted.json > $R/eval_base_compacted.log 2>&1
stage "E2a base + EDL gating (zero-shot)"
[ -f $R/eval_base_belief.json ]    || $PY scripts/evaluate.py $EV --protocol belief    --out $R/eval_base_belief.json    > $R/eval_base_belief.log 2>&1

# ---------------- E1: CompactionRL-4B baseline ----------------
stage "E1 CompactionRL-4B train"
[ -f $R/compactionrl/policy_final.pt ] || $PY scripts/train.py --method compaction --steps 60 $COMMON \
    --out_dir $R/compactionrl > $R/compactionrl.log 2>&1
[ -f $R/compactionrl/policy_final.pt ] || { echo "STAGE_FAILED compactionrl"; exit 1; }
stage "E1 evals"
[ -f $R/eval_comprl_compacted.json ] || $PY scripts/evaluate.py $EV --ckpt $R/compactionrl/policy_final.pt \
    --protocol compacted --out $R/eval_comprl_compacted.json > $R/eval_comprl_compacted.log 2>&1
[ -f $R/eval_comprl_single.json ] || $PY scripts/evaluate.py $EV --ckpt $R/compactionrl/policy_final.pt \
    --protocol single --out $R/eval_comprl_single.json > $R/eval_comprl_single.log 2>&1
rm -f $R/compactionrl/ckpt_latest.pt

# ---------------- E2: EDL-BeliefRL ----------------
stage "E2 EDL-BeliefRL train"
[ -f $R/beliefrl/policy_final.pt ] || $PY scripts/train.py --method belief --steps 60 $COMMON \
    --out_dir $R/beliefrl > $R/beliefrl.log 2>&1
[ -f $R/beliefrl/policy_final.pt ] || { echo "STAGE_FAILED beliefrl"; exit 1; }
stage "E2 eval"
[ -f $R/eval_beliefrl.json ] || $PY scripts/evaluate.py $EV --ckpt $R/beliefrl/policy_final.pt \
    --protocol belief --out $R/eval_beliefrl.json > $R/eval_beliefrl.log 2>&1
rm -f $R/beliefrl/ckpt_latest.pt

# ---------------- E3: EDL-BeliefRL + step-wise reward ----------------
stage "E3 BeliefRL+stepwise train"
[ -f $R/beliefrl_step/policy_final.pt ] || $PY scripts/train.py --method belief --steps 60 --shaping_bonus 0.3 $COMMON \
    --out_dir $R/beliefrl_step > $R/beliefrl_step.log 2>&1
[ -f $R/beliefrl_step/policy_final.pt ] || { echo "STAGE_FAILED beliefrl_step"; exit 1; }
stage "E3 eval"
[ -f $R/eval_beliefrl_step.json ] || $PY scripts/evaluate.py $EV --ckpt $R/beliefrl_step/policy_final.pt \
    --protocol belief --out $R/eval_beliefrl_step.json > $R/eval_beliefrl_step.log 2>&1
rm -f $R/beliefrl_step/ckpt_latest.pt

# ---------------- E4: RL-no-compaction-4B (secondary baseline) ----------------
stage "E4 RL-no-comp train"
[ -f $R/rl_nocomp/policy_final.pt ] || $PY scripts/train.py --method truncation --steps 40 $COMMON \
    --out_dir $R/rl_nocomp > $R/rl_nocomp.log 2>&1
[ -f $R/rl_nocomp/policy_final.pt ] || { echo "STAGE_FAILED rl_nocomp"; exit 1; }
stage "E4 evals"
[ -f $R/eval_rlnc_single.json ] || $PY scripts/evaluate.py $EV --ckpt $R/rl_nocomp/policy_final.pt \
    --protocol single --out $R/eval_rlnc_single.json > $R/eval_rlnc_single.log 2>&1
[ -f $R/eval_rlnc_compacted.json ] || $PY scripts/evaluate.py $EV --ckpt $R/rl_nocomp/policy_final.pt \
    --protocol compacted --out $R/eval_rlnc_compacted.json > $R/eval_rlnc_compacted.log 2>&1
rm -f $R/rl_nocomp/ckpt_latest.pt

stage "aggregate"
$PY scripts/aggregate.py --dir $R > $R/summary.json 2> $R/aggregate.log
stage "EDL_PIPELINE_DONE"
