# Agentic Evidential Verifier

Experiments for Provenance-Corrected Evidential Verification.

The initial minimal experiment uses synthetic target-centered evidence graphs and gold local EDL evidence vectors. A separate real-data experiment path now loads local AVeriTeC, RAGTruth, and prepared FEVER-style files, trains lightweight local EDL and dependency modules, and evaluates oracle plus learned provenance-corrected fusion on controlled dependency stress graphs.

## Commands

Experiment configs and outputs are organized by dated bundle:

```text
experiments/06-26-26/
  configs/
  outputs/
```

The root `configs` and `outputs` paths are compatibility symlinks to the current
dated bundle, so older paths still resolve.

Run tests:

```bash
make test
```

Run the initial minimal experiment:

```bash
make run-initial
```

Equivalent direct command:

```bash
python3 -m agentic_ev.experiments.initial_minimal --config configs/initial_minimal.yaml
```

Quick fixture run:

```bash
make run-fixture
```

Run the real-data training path on tiny real-shaped fixtures:

```bash
make run-real-fixture
```

This verifies the real adapters, lightweight EDL training, learned dependency estimator, fusion, metrics, and plots. It is not a real benchmark result.

Download the public real-data Parquet files used by the default real config:

```bash
hf download pminervini/averitec --repo-type dataset --include "data/*.parquet" --local-dir data/raw/averitec_hf
hf download wandb/RAGTruth-processed --repo-type dataset --include "data/*.parquet" --local-dir data/raw/ragtruth_processed_hf
```

Run the real-data training path on those local dataset files:

```bash
make run-real
```

`make run-real` reads `configs/real_experiment.yaml`. By default it expects:

- `data/raw/averitec_hf/data/train-00000-of-00001.parquet`
- `data/raw/averitec_hf/data/dev-00000-of-00001.parquet`
- `data/raw/ragtruth_processed_hf/data/train-00000-of-00001.parquet`
- `data/raw/ragtruth_processed_hf/data/test-00000-of-00001.parquet`

Edit those paths if your local dataset files live elsewhere. The command fails explicitly if the files are missing; it does not fall back to synthetic data.

Supported local input formats are JSONL, JSON, CSV, and Parquet. The adapters accept prepared FEVER-style rows with `claim`, `label`, and evidence text fields; AVeriTeC-style rows with `claim`, `label`/`verdict`, and QA evidence; and RAGTruth-style rows with `output`/`response`, retrieved source text, and hallucination labels. FEVER is not in the default real config because the public HF FEVER repo exposes claim/evidence references separately from the full wiki sentence text; add a prepared FEVER file with evidence text to the config when available.

Prepare FEVER from official annotation and wiki-page files:

```bash
mkdir -p data/raw/fever data/real
wget -c https://fever.ai/download/fever/train.jsonl -O data/raw/fever/train.jsonl
wget -c https://fever.ai/download/fever/wiki-pages.zip -O data/raw/fever/wiki-pages.zip
make prepare-fever
```

Then run the FEVER-inclusive real config:

```bash
make run-real-fever
```

`make prepare-fever` joins FEVER evidence page/sentence references to wiki sentence text and writes `data/real/fever_train_prepared.jsonl`. The FEVER wiki pages archive is large, so it is not downloaded by `make run-real`.

## Outputs

The default run writes to `experiments/06-26-26/outputs/initial_minimal/`.
The compatibility path `outputs/initial_minimal/` points to the same location.
Artifacts include:

- `data/base_graphs.jsonl`
- `data/base_graphs.train.jsonl`
- `data/base_graphs.dev.jsonl`
- `data/base_graphs.test.jsonl`
- `data/stress_graphs.jsonl`
- `data/local_evidence.jsonl`
- `data/oracle_dependencies.jsonl`
- `data/fusion_results.jsonl`
- `data/baseline_results.jsonl`
- `data/dependency_estimator_pairs.jsonl`
- `data/schema.graph.json`
- `data/human_audit_sample.jsonl`
- `metrics/per_graph_results.csv`
- `metrics/summary.csv`
- `metrics/summary.json`
- `reports/schema_validation_report.md`
- `reports/data_volume_report.md`
- `reports/projector_diagnostics.md`
- `reports/local_edl_diagnostics.md`
- `reports/oracle_dependency_report.md`
- `reports/fusion_report.md`
- `reports/baseline_report.md`
- `reports/baseline_access_table.csv`
- `reports/evaluation_report.md`
- `reports/evaluation_acceptance.csv`
- `reports/result_narrative.md`
- `reports/dataset_stress_summary.csv`
- `reports/main_metrics_table.csv`
- `reports/ablation_table.csv`
- `reports/failure_analysis.md`
- `reports/method_diagram.md`
- `reports/reproducibility_checklist.md`
- `reports/dependency_estimator_report.md`
- `reports/dependency_estimator_metrics.csv`
- `plots/duplicate_count_vs_concentration.png`
- `plots/duplicate_count_vs_concentration.csv`
- `plots/duplicate_count_vs_support_probability.png`
- `plots/duplicate_count_vs_support_probability.csv`
- `plots/independent_evidence_count_vs_concentration.png`
- `plots/independent_evidence_count_vs_concentration.csv`
- `plots/duplicate_support_plus_rare_refute.png`
- `plots/duplicate_support_plus_rare_refute.csv`
- `plots/calibration_by_perturbation.png`
- `plots/calibration_by_perturbation.csv`

The real fixture run writes to `experiments/06-26-26/outputs/real_fixture/`;
the real local-file run writes to `experiments/06-26-26/outputs/real_experiment/`.
The compatibility paths under `outputs/` point to the same locations. Real-run specific artifacts include:

- `data/trained_local_evidence.jsonl`
- `data/learned_dependency_estimator_pairs.jsonl`
- `models/trained_local_edl.json`
- `models/trained_dependency_estimator.json`
- `reports/trained_local_edl_diagnostics.md`
- `reports/learned_dependency_estimator_report.md`
- `reports/real_experiment_report.md`

## Current Scope

`make run-initial` remains an oracle-fusion mechanism demo: synthetic graphs, gold/synthetic local EDL vectors, oracle dependency labels, and a deterministic rule dependency-estimator baseline.

`make run-real` is the real-local-file training path: local real dataset rows are converted to `GraphRecord`, a hashed softmax local EDL head is trained, a hashed pairwise dependency estimator is trained from controlled stress labels, and `learned_provenance_corrected_edl` is evaluated alongside the oracle upper bound. It does not download datasets, train a large pretrained encoder, or prove long-horizon trace reasoning. Use `configs/real_experiment_with_fever.yaml` after FEVER preparation to include FEVER in the same real pipeline.
