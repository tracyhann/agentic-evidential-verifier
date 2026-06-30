# Experiment Bundle: 06-29

This bundle is for the Tau-Bench evidence-fusion and mass-correction experiment.

## Goal

Run a Tau-Bench-only experiment that tests whether provenance-corrected EDL
fusion prevents mass inflation from repeated or derivative tool-agent evidence
while preserving independent tool/state/policy support and refute signals.

## Contents

- `PLAN.md`: implementation plan for the Tau-Bench experiment.
- `configs/tau_bench_fusion.yaml`: runnable run configuration.
- `examples/tau_bench_graph_example.json`: representative converted graph.
- `schemas/`: reserved for local schema additions when implementation starts.
- `outputs/`: reserved for generated outputs after implementation.

## Status

Implementation started. The fixture path runs with the offline hashing encoder.
Full Tau-Bench runs require local Tau-Bench raw files under `data/raw/tau_bench/`.

## Commands

Run tests:

```bash
make test
```

Run the configured Tau-Bench experiment with the real 512-dim text encoder:

```bash
make run-tau-bench
```

The default config uses a frozen SentenceTransformer encoder:

```yaml
text_encoder:
  mode: sentence_transformer
  model_name: sentence-transformers/all-mpnet-base-v2
  output_dim: 512
  projection_seed: 20260629
```

The local environment used for the first full run had:

```bash
python3 -m pip install --user sentence-transformers==2.7.0 transformers==4.41.2
```

For offline fixture/smoke runs, override the encoder:

```yaml
text_encoder:
  mode: hashing
  output_dim: 512
```

## Existing Experiment Compatibility

The previous real-data experiment remains in `experiments/06-26-26/`. The root
`configs` and `outputs` symlinks point there so existing reports and commands
continue to resolve.
