# Provenance-Corrected Evidential Verification — First Experiment Results

> **一句话结论（中文）**：在受控的“证据依赖”压力测试下，朴素证据融合（naive EDL）会因为重复/派生/记忆改写的证据而虚增 Dirichlet 证据质量并变得过度自信；我们的**来源溯源校正 + 冲突保留融合**把这种虚增几乎完全消除（膨胀斜率下降 ~100%），同时仍然对**真正独立的新证据**敏感，并且在大量重复支持中**保住了那一条独立的反驳证据**；用**学习到的依赖估计器**替换 oracle 依赖后，几乎不损失收益。

## Minimal claim

Naive evidential (EDL) fusion increases Dirichlet concentration when dependent evidence is duplicated or transformed (paraphrase, memory summary, intermediate claim, same-source chunking). **Provenance-corrected, conflict-aware fusion** removes this evidence-mass inflation, stays sensitive to genuinely independent evidence, and preserves an independent refutation under many duplicate supports. Replacing oracle dependencies with a **learned dependency estimator** retains essentially all of the benefit. This is a *mechanism* result under controlled dependency stress, not a claim of full long-horizon trace reasoning or faithful epistemic uncertainty.

## Headline numbers (test split)

- **Evidence-inflation slope (duplicate count → concentration), NLI local scorer:** naive **6.18** → ours (oracle) **-0.00**  (**100.0%** reduction; paired bootstrap p<0.001).
- **Same, gold local evidence (fusion isolated):** naive **4.40** → ours **-0.00** (100.0% reduction).
- **Learned vs oracle dependency (downstream fusion):** inflation slope -0.007 vs -0.000; independent slope 6.30 vs 6.31; conflict preservation 0.531 vs 0.531.

## Dataset & setup

- **Base graphs:** 3628 target-centered evidence graphs from real **AVeriTeC** claims (4-way verdict → support/refute/insufficient/conflict) plus controlled synthetic seeds. Splits (leakage-safe by base id): {'train': 2540, 'dev': 570, 'test': 518}; label totals {'support': 986, 'refute': 2062, 'conflict': 248, 'insufficient': 332}; mean evidence nodes/graph 2.743; split leakage 0.
- **Note on splits:** AVeriTeC's official test set is unlabeled, so we re-split the labeled train+dev pool by base `example_id` into our own train/dev/test. These numbers are on a custom split and are **not comparable to the AVeriTeC leaderboard**; the task here is the dependency-stress mechanism, not AVeriTeC verdict accuracy.
- **Dependency-stress benchmark:** {'train': 48260, 'dev': 10830, 'test': 9842} records across 19 perturbation families (duplicate ×2/5/10, same-source chunks, paraphrase, memory summary, intermediate claim, untagged paraphrase, missing evidence, independent support ×1/2/5/10, independent refute, duplicate-support+rare-refute ×1/2/4/8).
- **Encoder (frozen):** BAAI/bge-small-en-v1.5 (384-d). **Learned local scorer (Mode B):** NLI model `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (73053 cached (evidence, claim) pairs). **Gold local scorer (Mode A):** stance-derived evidence (isolates fusion).
- **Hardware/env:** GPU env `aev` (PyTorch cu128, NVIDIA RTX PRO 6000 Blackwell / sm_120). Fusion/metrics are deterministic on CPU from cached features.

## Main metrics — realistic NLI local scorer (test)

| system            | copy_inv_S(↓)       | deriv_inflation(↓)   | inflation_slope(↓)   | independent_slope(↑)   |   conflict_preserve(↑) |   overconf_support(↓) |   ECE_clean(↓) |   ECE_stress(↓) |   Brier_stress(↓) |   NLL_stress(↓) |   acc_stress |
|:------------------|:--------------------|:---------------------|:---------------------|:-----------------------|-----------------------:|----------------------:|---------------:|----------------:|------------------:|----------------:|-------------:|
| naive_edl         | 28.84 [28.62,29.07] | 6.18 [6.14,6.21]     | 6.18 [6.13,6.23]     | 6.04 [6.03,6.05]       |                  0.052 |                 0.925 |          0.306 |           0.398 |             0.951 |           1.732 |        0.325 |
| softmax           | nan [nan,nan]       | nan [nan,nan]        | nan [nan,nan]        | nan [nan,nan]          |                  0.062 |                 0.929 |          0.455 |           0.505 |             1.075 |           2.561 |        0.325 |
| source_dedup      | 0.00 [0.00,0.00]    | 6.18 [6.14,6.21]     | -0.00 [-0.00,-0.00]  | 6.04 [6.03,6.05]       |                  0.498 |                 0.388 |          0.324 |           0.345 |             0.907 |           1.635 |        0.332 |
| semantic_dedup    | 0.00 [0.00,0.00]    | 1.45 [1.32,1.58]     | -0.00 [-0.00,-0.00]  | 0.80 [0.72,0.89]       |                  0.512 |                 0.365 |          0.296 |           0.31  |             0.87  |           1.554 |        0.331 |
| provenance_only   | 0.00 [0.00,0.00]    | 2.21 [2.12,2.30]     | -0.00 [-0.00,-0.00]  | 6.04 [6.03,6.05]       |                  0.498 |                 0.388 |          0.286 |           0.292 |             0.841 |           1.504 |        0.336 |
| semantic_only_dep | 9.68 [9.58,9.79]    | 1.95 [1.91,1.99]     | 2.19 [2.18,2.21]     | 2.38 [2.37,2.39]       |                  0.06  |                 0.921 |          0.248 |           0.325 |             0.88  |           1.56  |        0.324 |
| learned_corrected | 0.10 [0.05,0.15]    | 1.68 [1.56,1.78]     | -0.01 [-0.01,-0.00]  | 6.30 [6.26,6.33]       |                  0.531 |                 0.388 |          0.307 |           0.3   |             0.861 |           1.543 |        0.34  |
| oracle_corrected  | 0.00 [0.00,0.00]    | 1.01 [0.89,1.13]     | -0.00 [-0.00,-0.00]  | 6.31 [6.27,6.35]       |                  0.531 |                 0.388 |          0.3   |           0.299 |             0.865 |           1.552 |        0.344 |

_Arrows: ↓ lower is better, ↑ higher. `copy_inv_S` = |S(dup_xk)−S(clean)|; `deriv_inflation` = mean |S(derivative)−S(clean)| over paraphrase/memory/intermediate/untagged; `inflation_slope` = slope of S vs duplicate count; `independent_slope` = slope of S vs independent-evidence count; `conflict_preserve` = fraction of duplicate-support+rare-refute cases where refute+conflict mass ≥ support mass; `overconf_support` = fraction predicting confident support under that conflict._

## Main metrics — gold local evidence, fusion isolated (test)

| system            | copy_inv_S(↓)       | deriv_inflation(↓)   | inflation_slope(↓)   | independent_slope(↑)   |   conflict_preserve(↑) |   overconf_support(↓) |   ECE_clean(↓) |   ECE_stress(↓) |   Brier_stress(↓) |   NLL_stress(↓) |   acc_stress |
|:------------------|:--------------------|:---------------------|:---------------------|:-----------------------|-----------------------:|----------------------:|---------------:|----------------:|------------------:|----------------:|-------------:|
| naive_edl         | 20.53 [20.53,20.53] | 4.40 [4.40,4.40]     | 4.40 [4.40,4.40]     | 4.40 [4.40,4.40]       |                      0 |                     1 |          0.278 |           0.194 |             0.157 |           0.429 |        0.919 |
| softmax           | nan [nan,nan]       | nan [nan,nan]        | nan [nan,nan]        | nan [nan,nan]          |                      0 |                     1 |          0.088 |           0.1   |             0.128 |           0.378 |        0.919 |
| source_dedup      | 0.00 [0.00,0.00]    | 4.40 [4.40,4.40]     | 0.00 [0.00,0.00]     | 4.40 [4.40,4.40]       |                      1 |                     0 |          0.282 |           0.242 |             0.193 |           0.49  |        0.919 |
| semantic_dedup    | 0.00 [0.00,0.00]    | 0.49 [0.43,0.56]     | 0.00 [-0.00,0.00]    | 0.54 [0.48,0.60]       |                      1 |                     0 |          0.298 |           0.281 |             0.201 |           0.514 |        0.919 |
| provenance_only   | 0.00 [0.00,0.00]    | 1.10 [1.10,1.10]     | 0.00 [-0.00,0.00]    | 4.40 [4.40,4.40]       |                      1 |                     0 |          0.305 |           0.295 |             0.207 |           0.528 |        0.919 |
| semantic_only_dep | 6.90 [6.84,6.95]    | 1.38 [1.36,1.41]     | 1.56 [1.56,1.57]     | 1.73 [1.73,1.74]       |                      0 |                     1 |          0.36  |           0.272 |             0.215 |           0.529 |        0.919 |
| learned_corrected | 0.08 [0.05,0.12]    | 0.57 [0.53,0.61]     | -0.01 [-0.01,-0.00]  | 5.00 [4.93,5.07]       |                      1 |                     0 |          0.29  |           0.286 |             0.151 |           0.387 |        0.963 |
| oracle_corrected  | 0.00 [0.00,0.00]    | 0.00 [0.00,0.00]     | -0.00 [-0.00,0.00]   | 5.02 [4.96,5.09]       |                      1 |                     0 |          0.288 |           0.283 |             0.149 |           0.383 |        0.963 |

## Rare-refute retention — p(refute)+p(conflict) vs duplicate-support count (NLI)

| system            |   k=1 |   k=2 |   k=4 |   k=8 |
|:------------------|------:|------:|------:|------:|
| naive_edl         | 0.328 | 0.245 | 0.165 | 0.102 |
| softmax           | 0.259 | 0.175 | 0.109 | 0.064 |
| source_dedup      | 0.328 | 0.328 | 0.328 | 0.328 |
| semantic_dedup    | 0.343 | 0.343 | 0.343 | 0.343 |
| provenance_only   | 0.328 | 0.328 | 0.328 | 0.328 |
| semantic_only_dep | 0.369 | 0.312 | 0.228 | 0.15  |
| learned_corrected | 0.379 | 0.379 | 0.379 | 0.379 |
| oracle_corrected  | 0.379 | 0.379 | 0.379 | 0.379 |

Naive/softmax collapse toward confident support as duplicate support grows; oracle/learned-corrected stay flat (the one independent refutation survives).

## Per-family calibration — naive vs corrected (NLI)

| family                   | system           |    ECE |   Brier |    NLL |
|:-------------------------|:-----------------|-------:|--------:|-------:|
| clean_single             | naive_edl        | 0.3058 |  0.8584 | 1.5514 |
| clean_single             | oracle_corrected | 0.2999 |  0.8565 | 1.546  |
| duplicate_x2             | naive_edl        | 0.3709 |  0.9064 | 1.6406 |
| duplicate_x2             | oracle_corrected | 0.2999 |  0.8565 | 1.546  |
| duplicate_x5             | naive_edl        | 0.4509 |  0.9998 | 1.8495 |
| duplicate_x5             | oracle_corrected | 0.2999 |  0.8565 | 1.546  |
| duplicate_x10            | naive_edl        | 0.4993 |  1.0701 | 2.0644 |
| duplicate_x10            | oracle_corrected | 0.2999 |  0.8565 | 1.546  |
| paraphrase_duplicate     | naive_edl        | 0.3521 |  0.899  | 1.6211 |
| paraphrase_duplicate     | oracle_corrected | 0.2764 |  0.8518 | 1.5309 |
| memory_summary           | naive_edl        | 0.3801 |  0.9123 | 1.6404 |
| memory_summary           | oracle_corrected | 0.2928 |  0.8584 | 1.5405 |
| intermediate_claim_reuse | naive_edl        | 0.3673 |  0.9072 | 1.6322 |
| intermediate_claim_reuse | oracle_corrected | 0.2929 |  0.8555 | 1.5352 |
| untagged_paraphrase      | naive_edl        | 0.3521 |  0.899  | 1.6211 |
| untagged_paraphrase      | oracle_corrected | 0.2764 |  0.8518 | 1.5309 |
| same_source_chunks       | naive_edl        | 0.4585 |  1.0122 | 1.7889 |
| same_source_chunks       | oracle_corrected | 0.3819 |  0.93   | 1.6381 |

Naive ECE/Brier/NLL climb monotonically with duplicate count; corrected stays flat (calibration under dependency shift).

## Learned dependency estimator (component 10)

- **Realistic model (leakage-free features; gold-derived stance EXCLUDED):** dependency-type macro-F1 **0.800**, same-community F1 **0.976**, D MAE **0.015**, independent-conflict recall **0.632**.
- **Ablations:** no-lineage (also drop parent link) → type-F1 0.477, D MAE 0.139 (explicit lineage drives fine type/D); no-text (also drop cosine+lexical) → type-F1 0.418, same-community F1 0.893 (semantics needed to catch untagged paraphrase).
- **Leakage diagnostic** (`with_gold_stance`, NOT used for headline): adding the gold-derived stance features inflates type-F1 to 0.875 and independent-conflict recall to 1.000 — which is why we exclude them. The realistic model above is the honest result.
- **Downstream (realistic learned vs oracle):** the realistic learned dependencies retain the oracle benefit — inflation slope -0.007 vs -0.000, independent slope 6.30 vs 6.31, conflict preservation 0.531 vs 0.531.

## Baseline feature access (honesty table)

| system            | text   | source/doc ids   | semantic emb   | explicit provenance   | oracle dependency   |
|:------------------|:-------|:-----------------|:---------------|:----------------------|:--------------------|
| naive_edl         | yes    | no               | no             | no                    | no                  |
| softmax           | yes    | no               | no             | no                    | no                  |
| source_dedup      | yes    | yes              | no             | no                    | no                  |
| semantic_dedup    | yes    | no               | yes            | no                    | no                  |
| provenance_only   | yes    | yes              | no             | yes                   | no                  |
| semantic_only_dep | yes    | no               | yes            | no                    | no                  |
| learned_corrected | yes    | yes              | yes            | yes                   | no                  |
| oracle_corrected  | yes    | yes              | no             | yes                   | yes                 |

## Figures

![Method: target-centered graph → local EDL → dependency (oracle/learned) → corrected fusion → certificate.](artifacts/figures/fig0_method_diagram.png)

*Method: target-centered graph → local EDL → dependency (oracle/learned) → corrected fusion → certificate.*

![Duplicate count vs concentration: naive inflates, corrected flat.](artifacts/figures/fig1_duplicate_concentration.nli.png)

*Duplicate count vs concentration: naive inflates, corrected flat.*

![Duplicate count vs p(support): corrected stable.](artifacts/figures/fig2_duplicate_psupport.nli.png)

*Duplicate count vs p(support): corrected stable.*

![Independent-evidence count vs concentration: corrected rises; semantic-dedup wrongly flat.](artifacts/figures/fig3_independent_concentration.nli.png)

*Independent-evidence count vs concentration: corrected rises; semantic-dedup wrongly flat.*

![Duplicate support + 1 rare refute: corrected preserves refute/conflict.](artifacts/figures/fig4_rare_refute_retention.nli.png)

*Duplicate support + 1 rare refute: corrected preserves refute/conflict.*

![Calibration (ECE) by perturbation family: correction improves dependency-shift cases.](artifacts/figures/fig5_calibration_by_family.nli.png)

*Calibration (ECE) by perturbation family: correction improves dependency-shift cases.*

## Known limitations

- **Gold-mode (Mode A) is an idealized upper bound:** its per-node stances are derived deterministically from the target verdict, so the gold-mode 1.0 conflict preservation, 0 overconfident-support, and the accuracy gain are partly correct-by-construction. The **realistic NLI-mode numbers are the primary result**; gold mode only isolates the fusion operator.
- Oracle dependency labels are an upper bound; the learned estimator closes most of the gap but is trained on synthetic perturbation structure.
- Perturbations are controlled/synthetic (paraphrase, memory, chunking via deterministic rules); real long-horizon trace dependency may be messier.
- The NLI local scorer is imperfect (its noise is why NLI-mode conflict preservation is ~0.56 vs 1.0 in gold mode); fusion errors and scorer errors interact.
- Same-source chunks are intentionally treated as a partial-credit family (capped sum), not exact duplicates.
- EDL uncertainty semantics are debated; we report corrected evidence mass + calibration behavior, not faithful epistemic uncertainty.

## Reproduce

```bash
conda activate aev
bash scripts/run_all.sh
```

Pipeline: `aev.data_prep` → `aev.stress` → `aev.projector` → `aev.local_edl --mode nli` → `aev.predict --with-learned` → `aev.evaluation` → `aev.learned_dependency` → `aev.plots` → `aev.report`.