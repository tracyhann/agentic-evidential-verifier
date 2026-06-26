# Agentic Evidential Verifier — Provenance-Corrected Evidential Verification

Implementation of the **06-24 first experiment**: a mechanism demonstration that
**provenance-corrected, conflict-aware evidential (EDL) fusion** controls
artificial Dirichlet evidence-mass inflation caused by duplicate/derivative
evidence, while staying sensitive to genuinely independent evidence and
preserving independent conflict.

See [`project-plans/`](project-plans/) for the design and
[`RESULTS.md`](RESULTS.md) for the generated results.

## Quickstart

```bash
conda env create -f environment.yml      # or reuse env `aev`
conda activate aev
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
bash scripts/run_all.sh                   # ~5 min on one Blackwell GPU
```

The pipeline auto-downloads AVeriTeC (train/dev) on first run if
`data/averitec/{train,dev}.json` are absent.

## Pipeline (`src/aev/`)

| Stage | Module | Output |
| --- | --- | --- |
| 01 data prep | `data_prep.py` | base target-centered graphs (AVeriTeC + synthetic seeds) |
| 02 stress | `stress.py` | 18-family dependency-stress benchmark + oracle provenance |
| 03 projector | `projector.py` | frozen `bge-small` embeddings + pair features |
| 04 local EDL | `local_edl.py` | per-node evidence: gold (Mode A) / NLI (Mode B) |
| 05 oracle dep | `oracle_dependency.py` | dependency matrix, communities, conflict flags |
| 06 fusion | `fusion.py` | naive / oracle-community / dep-weighted / conflict-aware |
| 07 baselines | `baselines.py` | source/semantic dedup, provenance-only, semantic-only, softmax |
| 08 eval | `predict.py`, `metrics.py`, `evaluation.py` | predictions, metric tables, bootstrap CIs |
| 09 report | `plots.py`, `report.py` | figures, `RESULTS.md` |
| 10 learned dep | `learned_dependency.py` | learned dependency estimator + ablations + downstream delta |

## Key result

Evidence-inflation slope (duplicate count → Dirichlet concentration), realistic
NLI local scorer, AVeriTeC test split:

```
naive EDL  : slope ≈ 6.2   (mass inflates with copies)
ours       : slope ≈ 0.0   (~100% reduction, paired bootstrap p<0.001)
            + still rises for genuinely independent evidence (slope ≈ 6.3)
            + preserves the lone independent refute under many duplicate supports
learned dep: matches oracle within noise
```
