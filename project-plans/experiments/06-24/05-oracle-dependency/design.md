# Oracle Dependency Design

## Purpose

Provide a deterministic upper-bound dependency signal for the first experiment. The oracle dependency module uses perturbation provenance, not learned semantic inference. This lets the experiment answer the central mechanism question first: if dependency is known, does corrected fusion fix evidence mass inflation?

## Inputs and Outputs

| Input | Output |
| --- | --- |
| Stress graph with generated provenance | Pairwise dependency matrix `D` |
| Perturbation family labels | Pairwise dependency type labels |
| Parent/child generation links | Evidence communities |
| Stance labels | Independent support/refute conflict flags |

## Oracle Rules

| Pattern | Dependency type | `D_ij` | Community assignment |
| --- | --- | ---: | --- |
| Same content hash | `exact_duplicate` | 1.00 | Same community |
| Generated paraphrase from parent | `derived_summary` | 0.90 | Same community |
| Memory summary from parent | `memory_reuse` | 0.90 | Same community |
| Intermediate claim from parent | `intermediate_claim_reuse` | 0.85 | Same community |
| Same source and document, different chunk | `same_source` | 0.60 | Same source-family community |
| Different source, same stance | `independent` | 0.00 | Separate community |
| Different source, opposite stance | `independent_conflict` | 0.00 | Separate community and conflict flag |
| Missing decisive evidence | `missing_evidence` | Not pairwise | Graph-level insufficiency flag |

## Community Construction

| Step | Operation |
| --- | --- |
| 1 | Create one initial community per original evidence node |
| 2 | Union exact duplicates with their parent community |
| 3 | Union paraphrases, memory summaries, and intermediate claims with parent community |
| 4 | Union same-document chunks into a source-family community, but mark as `same_source` rather than exact duplicate |
| 5 | Keep independent support and independent refute as separate communities |
| 6 | Emit a conflict flag when independent support and refute communities coexist |

## Established Method Choices

| Method choice | Use here | Citation |
| --- | --- | --- |
| Oracle upper-bound evaluation | Separate fusion correctness from dependency learning | Standard ablation logic used across verification systems such as FEVER pipelines |
| Evidence communities | Treat dependent evidence as one effective evidence unit | Related to minimal evidence groups in the [survey](../../../../surveys/related-works.md) |
| Explicit conflict handling | Do not collapse opposing independent evidence into one averaged score | Conflict/cherry-picking motivation in [AVeriTeC](../../../../surveys/papers/arxiv-2305-13117-averitec.pdf) |

## Non-Goals

| Non-goal | Reason |
| --- | --- |
| Learn semantic dependency | Deferred to `10-learned-dependency-estimator` |
| Infer hidden provenance | First experiment controls provenance |
| Solve retrieval | Evidence nodes are already provided |

## Acceptance Criteria

| Check | Passing condition |
| --- | --- |
| Duplicate grouping | Exact duplicate nodes always share a community |
| Independent preservation | Different-source independent evidence never merges only because text is similar |
| Conflict preservation | Opposite-stance independent communities are preserved separately |
| Symmetry | `D_ij == D_ji` for all pairs |
| Diagonal convention | `D_ii == 1.0` or explicitly masked in downstream code |
