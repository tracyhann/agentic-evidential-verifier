#!/bin/bash
# Full replication pipeline. Launch detached (setsid nohup) so it survives SSH loss.
# Order: base evals -> CompactionRL -> RL-no-compaction -> trained evals -> ablation.
set -x
cd /home/ttt/Desktop/agentic-evidential-rl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=./venv/bin/python
LR="${LR:-2e-6}"
CLR="${CLR:-3e-6}"
STEPS="${STEPS:-100}"

echo "=== [$(date)] base model evals ==="
$PY scripts/evaluate.py --protocol single --limit 200 --out runs/eval_base_single.json    > runs/eval_base_single.log 2>&1
$PY scripts/evaluate.py --protocol compacted --limit 200 --out runs/eval_base_compacted.json > runs/eval_base_compacted.log 2>&1

echo "=== [$(date)] train CompactionRL ==="
$PY scripts/train.py --method compaction --steps ${STEPS_MAIN:-$STEPS} --lr $LR --critic_lr $CLR \
    --out_dir runs/compactionrl > runs/compactionrl.log 2>&1

echo "=== [$(date)] eval CompactionRL ==="
$PY scripts/evaluate.py --ckpt runs/compactionrl/policy_final.pt --protocol compacted --limit 200 \
    --out runs/eval_compactionrl_compacted.json > runs/eval_compactionrl_compacted.log 2>&1
$PY scripts/evaluate.py --ckpt runs/compactionrl/policy_final.pt --protocol single --limit 200 \
    --out runs/eval_compactionrl_single.json > runs/eval_compactionrl_single.log 2>&1

echo "=== [$(date)] train RL w/o compaction ==="
$PY scripts/train.py --method truncation --steps ${STEPS_NC:-$STEPS} --lr $LR --critic_lr $CLR \
    --out_dir runs/rl_nocomp > runs/rl_nocomp.log 2>&1

echo "=== [$(date)] eval RL w/o compaction ==="
$PY scripts/evaluate.py --ckpt runs/rl_nocomp/policy_final.pt --protocol compacted --limit 200 \
    --out runs/eval_rlnocomp_compacted.json > runs/eval_rlnocomp_compacted.log 2>&1
$PY scripts/evaluate.py --ckpt runs/rl_nocomp/policy_final.pt --protocol single --limit 200 \
    --out runs/eval_rlnocomp_single.json > runs/eval_rlnocomp_single.log 2>&1

if [ "${RUN_ABLATION:-1}" = "1" ]; then
  echo "=== [$(date)] ablation: - token-level loss norm ==="
  $PY scripts/train.py --method compaction --ablate_token_norm --steps ${STEPS_ABL:-$STEPS} --lr $LR --critic_lr $CLR \
      --out_dir runs/abl_tokennorm > runs/abl_tokennorm.log 2>&1
  $PY scripts/evaluate.py --ckpt runs/abl_tokennorm/policy_final.pt --protocol compacted --limit 200 \
      --out runs/eval_abl_tokennorm_compacted.json > runs/eval_abl_tokennorm_compacted.log 2>&1
fi

if [ "${RUN_ABLATION2:-0}" = "1" ]; then
  echo "=== [$(date)] ablation: - cross-trajectory GAE ==="
  $PY scripts/train.py --method compaction --ablate_cross_gae --steps ${STEPS_ABL:-$STEPS} --lr $LR --critic_lr $CLR \
      --out_dir runs/abl_crossgae > runs/abl_crossgae.log 2>&1
  $PY scripts/evaluate.py --ckpt runs/abl_crossgae/policy_final.pt --protocol compacted --limit 200 \
      --out runs/eval_abl_crossgae_compacted.json > runs/eval_abl_crossgae_compacted.log 2>&1
fi

echo "=== [$(date)] PIPELINE_DONE ==="
