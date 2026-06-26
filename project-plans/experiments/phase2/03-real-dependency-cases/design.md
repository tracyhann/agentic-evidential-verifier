# 03 — Real (non-synthetic) dependency cases

## Purpose

Answer "your perturbations are too clean." Show evidence inflation / overconfidence
arises from dependencies that occur *naturally* in real data, with NO synthetic
perturbation applied.

## Real dependency signals already present in AVeriTeC

| Natural dependency | How to detect (no perturbation) | Maps to |
| ------------------ | ------------------------------- | ------- |
| Same-source repeated evidence | ≥2 QA answers share `source_id` (domain) within one claim | `same_source` |
| Near-duplicate answers | cosine ≥ τ between two answers of the same claim | `derived/duplicate` |
| Conflicting / cherry-picked | AVeriTeC `Conflicting Evidence/Cherrypicking` label (248 claims) | independent conflict |

Build a **real-dependency subset**: claims whose evidence graph already contains
same-source or near-duplicate answers (a measurable fraction of AVeriTeC). For
these, compare naive vs corrected on copy-invariance / overconfidence WITHOUT
adding any synthetic node — communities come from the real source ids + semantic
near-duplicate detection (the realistic dependency provider, not oracle).

## RAGTruth (if downloadable, per recon)

Use response-vs-source grounding: derivative answer spans that restate the same
retrieved chunk are dependent support; ungrounded spans are insufficient. Provides
real derivative-evidence cases.

## Metrics

| Metric | On real subset |
| ------ | -------------- |
| Naive overconfidence on same-source-heavy claims | high |
| Corrected calibration improvement (ECE/Brier) on that subset | positive |
| Effective independent count vs naive node count | corrected lower, matches real source diversity |
| Conflict preservation on real `Conflicting/Cherrypicking` claims | corrected > naive |

## Acceptance

Corrected beats naive on calibration for the naturally-same-source subset, and
preserves the AVeriTeC-labelled conflicting cases — i.e. the effect is not an
artifact of synthetic generation.
