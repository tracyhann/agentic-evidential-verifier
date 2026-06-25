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

## Data Volume Plan

The first experiment only needs enough base targets to make paired perturbation curves stable. Each base target will produce multiple stressed graph variants, so the effective evaluation signal comes from within-target comparisons such as `clean_single` vs `duplicate_x10` vs `independent_refute`.

| Run size | Base targets | Stress variants per target | Total stressed graphs | Purpose |
| --- | ---: | ---: | ---: | --- |
| Smoke test | 100-300 | 10-12 | 1k-4k | Debug schema conversion, perturbation generation, fusion math, and plots |
| Initial minimal run | 300 | 10-12 | About 3k | First end-to-end oracle-fusion result; enough to verify the mass-correction mechanism before scaling |
| Mechanism demo | 500-1,000 | 10-12 | 6k-15k | Show duplicate mass correction and conflict preservation clearly |
| First serious run | 1,000-2,000 | 10-12 | 12k-30k | Recommended first paper-quality result with bootstrap confidence intervals |
| Robustness run | 2,000-5,000 | 10-20 | 30k-100k | Use after oracle fusion works, especially for learned scorers or dependency estimators |

Recommended target for the first serious run:

| Quantity | Target |
| --- | ---: |
| Base target-centered graphs | 1,500 |
| Stress variants per base target | 12 |
| Total stressed graph examples | About 18,000 |
| Human sanity audit | 100-200 stressed graphs |
| Optional learned local EDL scorer pairs | 50k-100k target/evidence pairs |
| Optional learned dependency estimator pairs | 100k-500k evidence-pair labels generated from stress graphs |

## Phase Sizing

| Phase | Data target | Stop condition |
| --- | ---: | --- |
| Phase 1: initial minimal oracle-fusion run | 300 base targets, about 3k stressed graphs | Duplicate curves and conflict plots render correctly |
| Phase 2: main oracle-fusion run | 1,500 base targets, about 18k stressed graphs | Corrected duplicate slope is much lower than naive slope and independent evidence still increases mass |
| Phase 3: learned local EDL scorer | 50k-100k target/evidence pairs | Local scorer beats majority baseline and does not erase the oracle-fusion effect |
| Phase 4: learned dependency estimator | 100k-500k evidence-pair labels | Learned dependency keeps most oracle-fusion benefit on held-out perturbation families |

## Label Balance Targets

Class balance matters more than raw scale because the core plots compare behavior by perturbation type and stance. Oversample rare conflict examples when necessary, but keep the original dataset label distribution in metadata for transparent reporting.

| Label type | Target share in base graphs | Notes |
| --- | ---: | --- |
| Support | 30-40% | Enough examples for duplicate-support and independent-support curves |
| Refute | 30-40% | Enough examples for duplicate-refute and independent-refute curves |
| Insufficient | 15-25% | Needed for missing-evidence and vacuity checks |
| Conflict or mixed | 5-15% | Oversample if rare; key for rare-refute and conflict preservation tests |

## Split Size Targets

For the 1,500-target first serious run:

| Split | Base targets | Approximate stressed graphs | Use |
| --- | ---: | ---: | --- |
| Train | 900 | 10,800 | Train optional local scorer or learned components |
| Dev | 300 | 3,600 | Tune fusion hyperparameters and thresholds |
| Test | 300 | 3,600 | Final paired metrics and plots |

For oracle-only fusion, train/dev/test still matter because tuning discount caps or conflict thresholds on test examples would overstate the result.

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
| `data_volume_report.md` | Base-target counts, stressed-graph counts, label balance, and audit sample counts |
| `human_audit_sample.jsonl` | 100-200 examples for manual sanity review |

## Acceptance Criteria

| Check | Passing condition |
| --- | --- |
| Schema validity | 100 percent of emitted graphs validate |
| Target uniqueness | No duplicate `target_id` within a graph |
| Split leakage | No base `example_id` appears in multiple splits |
| Evidence availability | At least one evidence node per non-synthetic base graph |
| Label coverage | Support, refute, insufficient, and conflict examples are counted separately |
| Main-run size | First serious run contains about 1,500 base targets and about 18,000 stressed graphs |
| Label balance | Support and refute are each at least 30 percent of base graphs, insufficient is at least 15 percent, and conflict/mixed is reported even if below target |
| Human audit | At least 100 stressed graphs are manually sanity-checked before claiming main results |
