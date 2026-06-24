# Experiment Map Design

## Purpose

This folder decomposes the 06-24 first experiment into implementation-sized components. The first experiment is a mechanism demonstration: show that provenance-corrected evidential fusion controls artificial Dirichlet evidence-mass growth caused by duplicate or derivative evidence, while still increasing mass for genuinely independent corroboration and preserving independent conflict.

This is not the long-horizon trace-reasoning experiment yet. Long-horizon traces can reuse these components later, but the immediate unit of proof is controlled dependency stress over target-centered evidence graphs.

## Component Map

| Step | Folder | Main responsibility | Primary output |
| --- | --- | --- | --- |
| 0 | `00-experiment-map` | Keep component boundaries explicit | Experiment component index |
| 1 | `01-data-preparation` | Normalize base examples into target-centered graphs | Base graph JSONL |
| 2 | `02-dependency-stress` | Generate duplicate, derivative, missing, independent, and conflict perturbations | Stress graph JSONL |
| 3 | `03-projector` | Convert target/evidence text and metadata into compact feature vectors | Node and pair embeddings |
| 4 | `04-local-edl-scorer` | Produce per-node evidence vectors for support/refute/insufficient/conflict states | Local Dirichlet evidence |
| 5 | `05-oracle-dependency` | Convert known perturbation provenance into dependency labels and communities | Oracle dependency matrix |
| 6 | `06-provenance-fusion` | Compare naive sum against provenance-corrected community fusion | Raw and corrected alpha |
| 7 | `07-baselines` | Provide non-provenance and non-EDL comparison systems | Baseline predictions and scores |
| 8 | `08-evaluation` | Compute copy-invariance, inflation, conflict, and calibration metrics | Metrics tables and plots |
| 9 | `09-reporting` | Package results into the minimal paper claim | Figures, tables, result narrative |
| 10 | `10-learned-dependency-estimator` | Optional next step after oracle correction works | Learned dependency model |

## Literature Alignment

| Design pressure | Survey support | Consequence for this experiment |
| --- | --- | --- |
| Apparent evidence is not necessarily justified support | Cross-cutting synthesis in the [related works survey](../../../../surveys/related-works.md) | Evaluate supportiveness and evidence mass, not citation count |
| AVeriTeC stresses real-world evidence sufficiency and conflict | [AVeriTeC](../../../../surveys/papers/arxiv-2305-13117-averitec.pdf) | Use AVeriTeC-style target/evidence examples when available |
| FEVER is useful but cleaner than real-world verification | [FEVER](../../../../surveys/papers/acl-N18-1074-fever.pdf) | Use FEVER only for optional local scorer pretraining |
| EDL gives convenient single-pass evidence scores but needs cautious interpretation | [Sensoy et al. 2018](../../../../surveys/papers/neurips-2018-sensoy-edl-classification.pdf), [Bengs et al.](../../../../surveys/papers/pmlr-bengs-2023-pitfalls-second-order-loss.pdf), [Juergens et al.](../../../../surveys/papers/pmlr-juergens-2024-relative-epistemic-edl.pdf), [Shen et al.](../../../../surveys/papers/neurips-2024-mirage-edl.pdf) | Claim corrected evidence mass and calibration behavior, not solved epistemic uncertainty |
| Subjective logic connects evidence mass to Dirichlet opinions | [Josang subjective logic chapter](../../../../surveys/papers/springer-josang-2016-subjective-logic-chapter.pdf) | Use Dirichlet concentration as the measured mass object |

## Scope Boundaries

| Included in first experiment | Deferred |
| --- | --- |
| Oracle dependency correction | End-to-end learned trace reasoning |
| Synthetic dependency stress | Full web-agent execution |
| Local evidence vectors from gold labels or a small EDL scorer | Large-scale retriever training |
| Naive EDL, dedup, semantic, provenance, and oracle baselines | Human-in-the-loop production verifier |
| Copy-invariance and conflict preservation plots | Runtime intervention policy |

## Success Criteria

| Criterion | Required result |
| --- | --- |
| Duplicate mass correction | Corrected concentration stays approximately flat as duplicate count increases |
| Independent evidence sensitivity | Corrected concentration increases when independent evidence communities are added |
| Conflict preservation | One independent refute community survives many duplicate support nodes |
| Baseline contrast | Naive EDL sum visibly inflates concentration under duplicates |
| Claim discipline | The report states evidence-mass correction, not full long-horizon verification |
