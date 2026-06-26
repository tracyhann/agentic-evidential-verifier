# Audit + calibration harness (nli, test)

## Selective prediction under dependency stress (AURC ↓, vacuity-ranked)
- naive_edl: AURC **0.724**, error-rate 0.672, vacuity↔error ρ=-0.155
- oracle_corrected: AURC **0.742**, error-rate 0.655, vacuity↔error ρ=-0.231

## Online intervention (proxy gold action, traces)
- macro-F1: corrected **0.586** vs naive 0.082

| action | precision | recall | f1 | support |
|---|---|---|---|---|
| continue | 0.0 | 0.0 | 0.0 | 0 |
| retrieve_independent | 0.622 | 0.96 | 0.755 | 300 |
| block_memory | 0.892 | 0.964 | 0.927 | 1500 |
| report_conflict | 0.393 | 0.417 | 0.405 | 600 |
| accept | 1.0 | 0.733 | 0.846 | 1200 |

Audit subset for human annotation: `artifacts/results/audit_subset.csv` (600 rows) + `annotation_schema.md` (proxy labels now; human labels are a column swap).