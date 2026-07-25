#!/bin/bash
cd /home/ttt/Desktop/agentic-evidential-rl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
./venv/bin/python scripts/train.py --method compaction --steps 15 --lr 2e-6 --critic_lr 3e-6 --vp_rollout_batches 2 --out_dir runs/probe_lr2e6 > runs/probe_lr2e6.log 2>&1
./venv/bin/python scripts/train.py --method compaction --steps 15 --lr 1e-5 --critic_lr 1.5e-5 --vp_rollout_batches 2 --out_dir runs/probe_lr1e5 > runs/probe_lr1e5.log 2>&1
echo PROBES_DONE
