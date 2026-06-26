# 04 — Audit subset + intervention calibration

## Purpose

Give the intervention policy and final uncertainty real (or proxy) ground truth,
so we can report intervention accuracy and calibration rather than only mechanism
behavior. Plan Phase 7.

## Audit subset

Select 300–1000 stress/trace records stratified by perturbation family and gold
label. Each gets labels: dependency type, sufficiency, conflict, correct
intervention. Two label sources:
- **Human** (the real target; we provide the annotation schema + a CSV template
  and the example renderer). Out of scope to collect here.
- **LLM-judge proxy** (runnable now ONLY if an API key is configured; otherwise a
  deterministic rule-judge derived from oracle provenance serves as a stand-in,
  clearly labelled "proxy, not human"). The harness is identical either way.

## Calibration / intervention metrics

| Metric | Definition |
| ------ | ---------- |
| Intervention accuracy | predicted action == gold action |
| Unnecessary-intervention rate | escalated when accept was correct |
| Accepted-answer accuracy | accuracy among accepted |
| Memory-block precision | blocked writes that were truly derivative/unsupported |
| Retrieve-independent precision | triggered when duplicates dominated |
| ECE / Brier / selective risk (AURC) | on the audited subset, clean vs stress |

## Deliverables

| Artifact | Description |
| -------- | ----------- |
| `audit_subset.csv` | sampled records + rendered text for annotation |
| `annotation_schema.md` | label definitions + guidelines |
| `aev.audit` | computes intervention + calibration metrics from a labels file |
| proxy run | rule/LLM-judge proxy metrics, labelled as proxy |

## Acceptance

The calibration + intervention harness runs end-to-end on the proxy labels and
emits the metric table; swapping in human labels is a file drop-in.
