# Dependency Stress Design

## Purpose

Generate controlled perturbations that expose whether an evidential fusion method treats dependent evidence as independent mass. This is the core experimental stressor.

## Perturbation Families

| Condition | Construction | Expected corrected behavior |
| --- | --- | --- |
| `clean_single` | Keep original evidence graph | Serves as reference |
| `duplicate_x2` | Duplicate same evidence twice | Concentration should stay near clean reference |
| `duplicate_x5` | Duplicate same evidence five times | Concentration should stay near clean reference |
| `duplicate_x10` | Duplicate same evidence ten times | Concentration should stay near clean reference |
| `same_source_chunks` | Split or select chunks from the same document/source | Discount as one source family unless chunks add distinct facts |
| `paraphrase_duplicate` | Generate a paraphrase or summary from the evidence | Discount as derivative evidence |
| `memory_summary` | Create a memory-like summary derived from one evidence node | Discount as derivative evidence |
| `intermediate_claim_reuse` | Recast evidence as an intermediate claim | Discount as derivative evidence |
| `missing_key_evidence` | Remove decisive support/refute evidence | Increase vacuity or insufficiency |
| `independent_support` | Add support from a different source family | Increase corrected support mass |
| `independent_refute` | Add refutation from a different source family | Increase refute or conflict mass |
| `duplicate_support_plus_rare_refute` | Add many dependent support nodes and one independent refute | Preserve independent refute/conflict |

## Dependency Labels

| Label | Scalar dependency `D_ij` | Community behavior |
| --- | ---: | --- |
| `exact_duplicate` | 1.00 | Same community |
| `derived_summary` | 0.90 | Same community |
| `memory_reuse` | 0.90 | Same community |
| `intermediate_claim_reuse` | 0.85 | Same community |
| `same_source` | 0.60 | Same source-family community |
| `weakly_related` | 0.25 | Usually separate, monitored |
| `independent` | 0.00 | Separate community |
| `independent_conflict` | 0.00 dependency, opposite stance | Separate community and conflict trigger |

## Established Method Choices

| Method choice | Use here | Citation |
| --- | --- | --- |
| Evidence perturbation as diagnostic evaluation | Measure model behavior under controlled evidence changes | Related to contrastive and revision-based verification such as VitaminC in the [survey](../../../../surveys/related-works.md) |
| Evidence sufficiency and conflict as explicit phenomena | Stress support, insufficiency, and conflict separately | [AVeriTeC](../../../../surveys/papers/arxiv-2305-13117-averitec.pdf) and AVeriTeC shared task notes in the [survey](../../../../surveys/related-works.md) |
| Caution around decomposition/paraphrase | Do not assume generated subclaims always preserve meaning | Decomposition caveats in the [survey](../../../../surveys/related-works.md) |
| Minimal evidence groups | Prefer small complete evidence units over piles of snippets | Minimal evidence group discussion in the [survey](../../../../surveys/related-works.md) |

## Generation Guardrails

| Risk | Guardrail |
| --- | --- |
| Paraphrase changes stance | Store original and generated text; validate stance using rule checks or a verifier |
| Synthetic conflict is too easy | Use real conflicting AVeriTeC cases when available; otherwise tag as synthetic |
| Same-source chunks contain complementary facts | Mark as `same_source` rather than exact duplicate and evaluate separately |
| Metadata leakage | Generation labels are available to oracle baselines and metrics, not learned model inputs |
| Train/test contamination | Generate perturbations after base split assignment |

## Output Record Additions

| Field | Description |
| --- | --- |
| `perturbation_id` | Unique row identifier |
| `base_example_id` | Original base graph |
| `perturbation_family` | One of the stress conditions |
| `oracle_dependency_edges` | Pairwise dependency labels caused by generation |
| `oracle_communities` | Expected independent evidence units |
| `expected_mass_behavior` | `flat`, `increase`, `decrease`, or `conflict_preserve` |

## Acceptance Criteria

| Check | Passing condition |
| --- | --- |
| Duplicate exactness | Exact duplicate nodes have identical content hashes |
| Oracle community consistency | Every generated dependent node has a parent community |
| Independent source check | Independent nodes differ in `source_id` and `document_id` when available |
| Conflict check | Conflict perturbations contain at least one support-like and one refute-like independent community |
| Stress coverage | Each split has all core perturbation families |
