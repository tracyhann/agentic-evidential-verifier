#!/usr/bin/env bash
# Full first-experiment pipeline. Assumes conda env `aev` (GPU, torch cu128).
#   conda activate aev && bash scripts/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
GPU="${CUDA_VISIBLE_DEVICES:-1}"
export CUDA_VISIBLE_DEVICES="$GPU"

echo "== [1/9] data preparation (AVeriTeC + synthetic seeds) =="
python -m aev.data_prep

echo "== [2/9] dependency-stress benchmark =="
python -m aev.stress

echo "== [3/9] projector (frozen encoder embeddings) =="
python -m aev.projector --encoder auto

echo "== [4/9] local EDL scorer (NLI evidence cache) =="
python -m aev.local_edl --mode nli

echo "== [5/9] predictions: all systems x {gold, nli}, with learned estimator =="
python -m aev.predict --modes gold nli --splits dev test --with-learned

echo "== [6/9] evaluation (metrics + tables + bootstrap CIs) =="
python -m aev.evaluation --modes gold nli --split test

echo "== [7/9] learned dependency estimator (ablations + downstream delta) =="
python -m aev.learned_dependency

echo "== [8/9] figures =="
python -m aev.plots --mode nli --split test
python -m aev.plots --mode gold --split test

echo "== [9/9] assemble RESULTS.md =="
python -m aev.report

echo "DONE. See RESULTS.md, artifacts/tables/, artifacts/figures/."
