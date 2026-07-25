#!/bin/bash
set -x
cd /home/ttt/Desktop/agentic-evidential-rl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=./venv/bin/python
echo "=== [$(date)] eval CompactionRL ==="
$PY scripts/evaluate.py --ckpt runs/compactionrl/policy_final.pt --protocol compacted --limit 200 --out runs/eval_compactionrl_compacted.json > runs/eval_compactionrl_compacted.log 2>&1
$PY scripts/evaluate.py --ckpt runs/compactionrl/policy_final.pt --protocol single --limit 200 --out runs/eval_compactionrl_single.json > runs/eval_compactionrl_single.log 2>&1
echo "=== [$(date)] train+eval RL w/o compaction ==="
$PY scripts/train.py --method truncation --steps 40 --lr 2e-6 --critic_lr 3e-6 --out_dir runs/rl_nocomp > runs/rl_nocomp.log 2>&1
$PY scripts/evaluate.py --ckpt runs/rl_nocomp/policy_final.pt --protocol compacted --limit 200 --out runs/eval_rlnocomp_compacted.json > runs/eval_rlnocomp_compacted.log 2>&1
$PY scripts/evaluate.py --ckpt runs/rl_nocomp/policy_final.pt --protocol single --limit 200 --out runs/eval_rlnocomp_single.json > runs/eval_rlnocomp_single.log 2>&1
echo "=== [$(date)] ablation -token-norm ==="
$PY scripts/train.py --method compaction --ablate_token_norm --steps 30 --lr 2e-6 --critic_lr 3e-6 --out_dir runs/abl_tokennorm > runs/abl_tokennorm.log 2>&1
$PY scripts/evaluate.py --ckpt runs/abl_tokennorm/policy_final.pt --protocol compacted --limit 200 --out runs/eval_abl_tokennorm_compacted.json > runs/eval_abl_tokennorm_compacted.log 2>&1
$PY scripts/aggregate.py > runs/summary.json 2>runs/aggregate.log
echo "=== [$(date)] RESUME_DONE ==="
