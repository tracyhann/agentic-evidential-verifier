# Provenance Fusion Design

## Purpose

Compare naive EDL evidence summation against provenance-corrected fusion. This is the central experimental method.

## Fusion Variants

| Variant | Formula | Purpose |
| --- | --- | --- |
| Naive EDL sum | `alpha_raw = 1 + sum_i e_i` | Shows evidence inflation under duplicates |
| Oracle community fusion | `alpha_corr = 1 + sum_C pool(e_i in C)` | Main corrected method for first experiment |
| Dependency-weighted fusion | `alpha_corr = 1 + sum_i w_i e_i` | Ablation for soft dependency weights |
| Conflict-aware fusion | Adds conflict mass when independent opposing communities exist | Preserves rare independent refutation |

## Community Pooling

| Community type | Pooling rule | Reason |
| --- | --- | --- |
| Exact duplicates | Per-state max | Guarantees copy-invariance |
| Derived summary/memory/intermediate claim | Per-state max of parent and derivative | Counts the underlying evidence once |
| Same-source chunks | Capped sum, reported separately | Allows limited complementary detail without treating chunks as fully independent |
| Independent corroboration | Sum across communities | Independent evidence should increase mass |
| Independent contradiction | Sum in opposing stance and trigger conflict rule | Conflict is evidence, not noise |

## Conflict Rule

| Signal | Operation |
| --- | --- |
| Independent support mass and independent refute mass both present | Add conflict evidence proportional to `min(E_support_ind, E_refute_ind)` |
| Duplicate support and no independent refute | Do not add conflict mass |
| Semantic similarity but different source and opposite stance | Preserve separate communities |

The conflict rule is inspired by Dempster-Shafer and subjective-logic treatments of belief mass and conflict, but implemented as a simple first-experiment mechanism. See [Josang](https://link.springer.com/chapter/10.1007/978-3-319-42337-1_4) and [Denoeux](https://doi.org/10.1109/72.839005).

## Established Method Choices

| Method choice | Use here | Citation |
| --- | --- | --- |
| Dirichlet evidence aggregation | Represent total evidence through concentration | [Sensoy et al.](https://arxiv.org/abs/1806.01768) |
| Subjective logic interpretation | Treat evidence mass, uncertainty, and base rates explicitly | [Josang](https://link.springer.com/chapter/10.1007/978-3-319-42337-1_4) |
| Multi-evidence graph reasoning motivation | Evidence pieces interact, so aggregation structure matters | [GEAR](https://arxiv.org/abs/1908.01843) and [KGAT](https://arxiv.org/abs/1910.09796) |
| Cautious uncertainty claim | Report corrected mass and calibration, not faithful epistemic decomposition | [Juergens et al.](https://arxiv.org/abs/2402.09056) and [Shen et al.](https://arxiv.org/abs/2402.06160) |

## Metrics Emitted by Fusion

| Metric | Definition |
| --- | --- |
| `S_raw` | `sum_k alpha_raw_k` |
| `S_corrected` | `sum_k alpha_corrected_k` |
| `inflation_gap` | `S_raw - S_corrected` |
| `p_raw` | `alpha_raw / S_raw` |
| `p_corrected` | `alpha_corrected / S_corrected` |
| `vacuity_raw` | `K / S_raw` |
| `vacuity_corrected` | `K / S_corrected` |
| `effective_independent_count` | Number or weighted count of oracle communities |

## Acceptance Criteria

| Stress case | Required behavior |
| --- | --- |
| `duplicate_x10` | Corrected concentration changes minimally relative to `clean_single` |
| `independent_support` | Corrected support mass increases relative to `clean_single` |
| `independent_refute` | Corrected refute or conflict mass increases |
| `duplicate_support_plus_rare_refute` | Corrected output avoids high-confidence support-only prediction |
| Same-source chunks | Report separately from exact duplicates to avoid overclaiming |
