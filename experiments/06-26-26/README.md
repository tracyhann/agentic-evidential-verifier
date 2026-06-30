# Experiment Bundle: 06-29-26

This directory is the self-contained bundle for the current Provenance-Corrected
EDL experiment family.

## Contents

- `configs/`: runnable YAML configs for this dated experiment bundle.
- `outputs/`: generated data, metrics, plots, models, and reports.

The repository root keeps `configs` and `outputs` as symlinks to this bundle for
backward compatibility with existing notebooks, IDE tabs, and older commands.

## Commands

From the repository root:

```bash
make test
make run-initial
make run-fixture
make run-real
make run-real-fixture
make run-real-fever
make run-real-scaled
```

The `Makefile` defaults to:

```bash
EXPERIMENT=experiments/06-29-26
CONFIG_DIR=experiments/06-29-26/configs
```

To run a different dated bundle later:

```bash
make run-real-fever EXPERIMENT=experiments/MM-DD-YY
```

## Data Boundary

Raw downloaded datasets remain in the root `data/` tree because they are shared
inputs, not generated artifacts from a single experiment run.

