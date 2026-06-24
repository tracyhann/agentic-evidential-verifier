# Learned Dependency Estimator Design

## Purpose

Define the optional follow-up after oracle fusion succeeds. The learned estimator predicts pairwise dependency type and scalar dependency from evidence pairs and provenance features.

This should not block the first experiment. The first experiment should first prove corrected fusion with oracle dependencies.

## Prediction Targets

| Output | Type | Labels |
| --- | --- | --- |
| `dependency_type` | Categorical | `exact_duplicate`, `same_source`, `derived_summary`, `memory_reuse`, `tool_result_reuse`, `independent`, `independent_conflict` |
| `D_ij` | Scalar | Continuous dependency in `[0, 1]` |
| `same_community` | Binary | Whether two nodes should be fused into one evidence community |
| `opposite_stance_independent` | Binary | Whether pair should trigger conflict preservation |

## Inputs

| Feature group | Examples | Leakage policy |
| --- | --- | --- |
| Text pair features | Embedding cosine, cross-encoder score, lexical overlap | Allowed |
| Source metadata | Same source ID, same document ID, chunk distance | Allowed |
| Explicit lineage | Parent ID, derived-from edge, summary edge | Allowed in realistic provenance setting; ablate separately |
| Node roles | Retrieved evidence, memory summary, intermediate claim | Allowed |
| Perturbation family | `duplicate_x10`, `memory_summary`, etc. | Forbidden |
| Dataset identity | FEVER, AVeriTeC, RAGTruth | Forbidden |

## Model Options

| Option | Description | When to use |
| --- | --- | --- |
| Rule baseline | Source/document/parent-link rules only | First learned-estimator baseline |
| Bi-encoder pair classifier | Uses frozen embeddings and metadata features | Cheap scalable model |
| Cross-encoder pair classifier | Encodes text pair jointly | Higher accuracy, higher cost |
| Graph-aware classifier | Adds neighborhood/community context | Later if pairwise model fails |

## Established Method Choices

| Method choice | Use here | Citation |
| --- | --- | --- |
| Semantic matching for evidence pairs | Capture paraphrase and semantic dependence | [Neural semantic matching for FEVER](../../../../surveys/papers/arxiv-1811-07039-neural-semantic-matching-fever.pdf) |
| Graph/evidence aggregation context | Use graph context only after pairwise baseline | [GEAR](../../../../surveys/papers/arxiv-1908-01843-gear.pdf), [KGAT](../../../../surveys/papers/arxiv-1910-09796-kgat.pdf) |
| Compact verifier approach | Prefer small trainable heads over giant judge models | [MiniCheck](../../../../surveys/papers/arxiv-2404-10774-minicheck.pdf) |
| Caution around similarity | Semantic similarity is not equivalent to dependence | Survey synthesis on supportiveness, conflict, and citation audit |

## Training and Splitting

| Rule | Reason |
| --- | --- |
| Train after base-example split | Prevent same target leakage |
| Hold out perturbation families | Test generalization beyond exact generation recipes |
| Run no-lineage ablation | Measures whether model depends entirely on explicit parent links |
| Run no-text ablation | Measures whether metadata alone solves the synthetic task |
| Evaluate independent conflict separately | Opposite stance should not be merged by semantic similarity |

## Metrics

| Metric | Purpose |
| --- | --- |
| Dependency type macro-F1 | Handles class imbalance |
| `D_ij` MAE | Scalar dependency quality |
| Same-community F1 | Directly tests fusion grouping |
| Independent-conflict recall | Ensures rare conflict survives |
| Downstream fusion delta | Measures whether learned dependencies retain oracle-fusion benefit |

## Acceptance Criteria

| Check | Passing condition |
| --- | --- |
| Rule baseline exists | Learned model is not compared in a vacuum |
| Held-out perturbation performance reported | Avoids generation-template overclaiming |
| Conflict recall tracked | Prevents semantic merge from erasing contradiction |
| Oracle gap reported | Shows how much benefit is lost relative to oracle correction |
