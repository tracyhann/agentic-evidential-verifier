#!/bin/bash
set -x
cd /home/ttt/Desktop/agentic-evidential-rl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=./venv/bin/python
until [ -f runs/rl_nocomp/policy_final.pt ]; do sleep 60; done
sleep 10
echo "=== [$(date)] eval RL w/o compaction ==="
$PY scripts/evaluate.py --ckpt runs/rl_nocomp/policy_final.pt --protocol compacted --limit 200 --out runs/eval_rlnocomp_compacted.json > runs/eval_rlnocomp_compacted.log 2>&1
$PY scripts/evaluate.py --ckpt runs/rl_nocomp/policy_final.pt --protocol single --limit 200 --out runs/eval_rlnocomp_single.json > runs/eval_rlnocomp_single.log 2>&1
rm -f runs/rl_nocomp/ckpt_latest.pt
echo "=== [$(date)] retrain CompactionRL (recovery of corrupt final ckpt) ==="
mv runs/compactionrl runs/compactionrl_run1
$PY scripts/train.py --method compaction --steps 60 --lr 2e-6 --critic_lr 3e-6 --out_dir runs/compactionrl > runs/compactionrl.log 2>&1
echo "=== [$(date)] eval CompactionRL ==="
$PY scripts/evaluate.py --ckpt runs/compactionrl/policy_final.pt --protocol compacted --limit 200 --out runs/eval_compactionrl_compacted.json > runs/eval_compactionrl_compacted.log 2>&1
$PY scripts/evaluate.py --ckpt runs/compactionrl/policy_final.pt --protocol single --limit 200 --out runs/eval_compactionrl_single.json > runs/eval_compactionrl_single.log 2>&1
rm -f runs/compactionrl/ckpt_latest.pt
echo "=== [$(date)] ablation -token-norm ==="
$PY scripts/train.py --method compaction --ablate_token_norm --steps 30 --lr 2e-6 --critic_lr 3e-6 --out_dir runs/abl_tokennorm > runs/abl_tokennorm.log 2>&1
$PY scripts/evaluate.py --ckpt runs/abl_tokennorm/policy_final.pt --protocol compacted --limit 200 --out runs/eval_abl_tokennorm_compacted.json > runs/eval_abl_tokennorm_compacted.log 2>&1
rm -f runs/abl_tokennorm/ckpt_latest.pt runs/abl_tokennorm/policy_final.pt
$PY scripts/aggregate.py > runs/summary.json 2>runs/aggregate.log
echo "=== [$(date)] DRIVER2_DONE ==="
