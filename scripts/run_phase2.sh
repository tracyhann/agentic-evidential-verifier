#!/usr/bin/env bash
# Phase-2 pipeline. Assumes phase-1 ran (base graphs, stress, embeddings, NLI cache).
#   conda activate aev && bash scripts/run_phase2.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"

echo "== [1] long-horizon traces =="
python -m aev.traces --max-per-split 300 --n-steps 20
python -m aev.local_edl --mode traces            # NLI evidence for trace nodes

echo "== [2] learned local EDL scorer (FEVER) + cache =="
python -m aev.local_edl_learned --max-train 60000 --epochs 12 --cache

echo "== [3] long-horizon online intervention (gold + nli) =="
python -m aev.longhorizon --mode nli  --split test
python -m aev.longhorizon --mode gold --split test

echo "== [4] inflation experiment in learned-scorer mode =="
python -m aev.predict --modes learned --splits test
python -m aev.evaluation --modes learned --split test

echo "== [5] real (non-synthetic) dependency cases =="
python -m aev.real_cases --mode nli --split test

echo "== [6] context compression =="
python -m aev.compression --mode nli --split test

echo "== [6b] REAL long-horizon traces — tau-bench (1,980 trajectories) =="
python -m aev.taubench

echo "== [7] audit + calibration harness =="
python -m aev.audit --mode nli --split test

echo "== [8] assemble RESULTS_PHASE2.md =="
python -m aev.report_phase2

echo "DONE. See RESULTS_PHASE2.md + artifacts/{tables,figures,results}/."
