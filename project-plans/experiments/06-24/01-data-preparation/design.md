# Data Preparation Design

## Purpose

Prepare base target-centered evidence graphs for the first experiment. The goal is not to solve retrieval. The goal is to create clean, inspectable graph records that later stress tests can duplicate, summarize, remove, or augment.

## Data Sources

| Source | Role in this experiment | Why this source |
| --- | --- | --- |
| AVeriTeC | Primary base examples | Real-world claims, QA-style web evidence, sufficiency labels, and conflict/cherry-picking cases. See [AVeriTeC](../../../../surveys/papers/arxiv-2305-13117-averitec.pdf). |
| RAGTruth | Optional grounding examples | Useful for answer/evidence grounding and unsupported spans. The 06-24 plan cites RAGTruth for this role. |
| FEVER | Optional pretraining only | Clean support/refute/NEI labels with evidence sentences. See [FEVER](../../../../surveys/papers/acl-N18-1074-fever.pdf). |
| Synthetic seed examples | Controlled sanity checks | Allows exact expected behavior before using noisy real data. |

## Canonical Graph Record

| Field | Type | Description |
| --- | --- | --- |
| `example_id` | string | Stable base-example identifier |
| `target` | object | Claim or answer span being verified |
| `evidence_nodes` | list | Candidate evidence artifacts |
| `candidate_support_edges` | list | Evidence-to-target stance edges |
| `provenance_edges` | list | Dependency or derivation edges |
| `labels` | object | Verdict, sufficiency, stance, and split labels |
| `metadata` | object | Dataset, source IDs, timestamps, and generation tags |

## Target Schema

| Field | Required | Notes |
| --- | --- | --- |
| `target_id` | Yes | Unique inside the graph |
| `target_type` | Yes | First experiment defaults to `Claim` or `AnswerSpan` |
| `content` | Yes | Text used by projector and scorer |
| `gold_label` | Yes | `support`, `refute`, `insufficient`, or `conflict` |

## Evidence Node Schema

| Field | Required | Notes |
| --- | --- | --- |
| `node_id` | Yes | Unique inside graph |
| `node_type` | Yes | `RetrievedEvidence`, `QAAnswer`, `GeneratedAnswerSpan`, `MemorySummary`, `IntermediateClaim` |
| `content` | Yes | Evidence text |
| `source_id` | Recommended | Used for source-dedup baseline and same-source perturbations |
| `document_id` | Recommended | More granular than source ID |
| `chunk_id` | Optional | Used for same-document chunk stress |
| `stance_label` | Training/eval | `supports`, `refutes`, `insufficient_for`, `mentions`, `conflicting` |
| `generation_tag` | Synthetic only | Tracks perturbation origin without feeding dataset identity to the model |

## Established Method Choices

| Method choice | Use here | Citation |
| --- | --- | --- |
| Retrieve-evidence-predict-verdict framing | Defines target/evidence/verdict structure | [FEVER](../../../../surveys/papers/acl-N18-1074-fever.pdf) |
| Real-world QA evidence paths | Use QA evidence as compact evidence nodes | [AVeriTeC](../../../../surveys/papers/arxiv-2305-13117-averitec.pdf) |
| Evidence-aware verification rather than claim-only classification | Keep evidence nodes explicit | [DeClarE](../../../../surveys/papers/arxiv-1809-06416-declare.pdf) |
| Avoid dataset-identity shortcuts | Store dataset name for splits only | Survey synthesis on dataset shortcuts and evidence quality in [related works](../../../../surveys/related-works.md) |

## Splitting Rules

| Split rule | Reason |
| --- | --- |
| Split by base `example_id`, not perturbation row | Prevent duplicate versions of the same target from leaking across train/dev/test |
| Keep `source_dataset` out of model features | Avoid dataset shortcuts |
| Keep `generation_tag` out of model features for learned models | Prevent the model from reading the answer key |
| Preserve generation metadata in evaluation files | Required for per-perturbation metrics |

## Deliverables

| Artifact | Description |
| --- | --- |
| `base_graphs.train.jsonl` | Base target-centered graphs |
| `base_graphs.dev.jsonl` | Development split |
| `base_graphs.test.jsonl` | Test split |
| `schema.graph.json` | JSON schema for graph records |
| `schema_validation_report.md` | Counts, missing fields, and split leakage checks |

## Acceptance Criteria

| Check | Passing condition |
| --- | --- |
| Schema validity | 100 percent of emitted graphs validate |
| Target uniqueness | No duplicate `target_id` within a graph |
| Split leakage | No base `example_id` appears in multiple splits |
| Evidence availability | At least one evidence node per non-synthetic base graph |
| Label coverage | Support, refute, insufficient, and conflict examples are counted separately |
