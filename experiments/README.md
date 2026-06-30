# Experiments

Experiment runs are organized as dated, self-contained bundles:

```text
experiments/MM-DD/ or experiments/MM-DD-YY/
  README.md
  configs/
  outputs/
```

`configs/` contains the YAML files used to run that dated experiment family.
`outputs/` contains generated graph records, metrics, plots, models, reports, and
run summaries.

The repository root may keep `configs` and `outputs` symlinks pointing at the
current active bundle for compatibility, but new experiment artifacts should live
under a dated bundle. Keep exploratory plans, schemas, and fixture examples in
the same bundle when the run is not implemented yet.

Raw downloaded datasets stay in `data/` because they are shared inputs across
experiment runs.
