#!/bin/bash
# E1' control: CompactionRL + the SAME step-wise gold-title reward as E3.
# Isolates whether E3's win over E1 comes from EDL gating or from the privileged reward.
set -x
cd /home/ttt/Desktop/agentic-evidential-rl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=./venv/bin/python
M="Qwen/Qwen3-4B"
COMMON="--model_name $M --mb_tokens 1536 --batch_size 48 --lr 2e-6 --critic_lr 3e-6"
EV="--model_name $M --limit 200"
R=runs_4b
echo "=== [$(date)] E1prime CompactionRL+stepwise train ==="
[ -f $R/comprl_step/policy_final.pt ] || $PY scripts/train.py --method compaction --steps 60 --shaping_bonus 0.3 $COMMON \
    --out_dir $R/comprl_step > $R/comprl_step.log 2>&1
[ -f $R/comprl_step/policy_final.pt ] || { echo "STAGE_FAILED comprl_step"; exit 1; }
echo "=== [$(date)] E1prime eval ==="
$PY scripts/evaluate.py $EV --ckpt $R/comprl_step/policy_final.pt --protocol compacted \
    --out $R/eval_comprl_step_compacted.json > $R/eval_comprl_step_compacted.log 2>&1
$PY scripts/evaluate.py $EV --ckpt $R/comprl_step/policy_final.pt --protocol single \
    --out $R/eval_comprl_step_single.json > $R/eval_comprl_step_single.log 2>&1
rm -f $R/comprl_step/ckpt_latest.pt
$PY scripts/aggregate.py --dir $R > $R/summary.json 2> $R/aggregate.log
echo "=== [$(date)] CONTROL_DONE ==="
