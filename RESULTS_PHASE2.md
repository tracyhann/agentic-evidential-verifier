# Phase 2 — Long-horizon verifier, learned scorer, real cases, audit, compression

> **中文一句话**:第一阶段证明了机制;第二阶段把它升级成**长程 agent 轨迹验证器**(在线检测虚增+干预)、用**自训练的 EDL 局部打分器**复现结论(堵"是不是 NLI 在干活")、在**真实 AVeriTeC 依赖**上验证(非合成)、给出**干预/校准审计**与**上下文压缩**收益,并完成 prior-art 定位。

## 1. Long-horizon traces + online intervention (item 1)

- **Naive falsely accepts inflating traces 98% of the time; corrected 0%.**
- Online intervention accuracy: corrected **0.796** vs naive 0.241 (gold-mode 0.983 vs 0.333).
- Inflation-detection AUROC (corrected gap, inflating vs healthy @len20): **0.967** (gold 1.000).
- Corrected intervenes by trace-prefix **5** (fires 0.97); naive never triggers retrieve/block (0.00).
- Late independent conflict reported @len20: corrected **0.417** vs naive 0.020 (the rare opposing source is drowned by duplicates for naive).

Figure: `artifacts/figures/p2_fig1_longhorizon.nli.png`. 3 regimes × prefixes {5,10,15,20} over 300 traces/split (inflating / healthy / conflict).

### 1b. REAL long-horizon traces — tau-bench (1,980 historical agent trajectories)

- Parsed **1928** real gpt-4o/sonnet-3.5 tool-use trajectories (mean **28.9 messages**, max 62) into tool-evidence provenance graphs.
- **61% of real trajectories contain evidence dependency** (59% restate a tool result; 9% re-query an identical (function,args)).
- A naive evidential verifier over-counts the agent's grounding: mean inflation **1.08×** (p99 1.43×, max 1.73×); on the 1182 dependency-bearing traces 20.3→18.3 independent units.
- Honest note: frontier agents are well-grounded, so real magnitude is modest; the synthetic memory-heavy regime is where inflation becomes severe. The verifier applies to BOTH. Figure: `artifacts/figures/p2_fig2_taubench.png`.

## 2. Learned local EDL scorer — trained by us on FEVER (item 2)

- Our EDL head (frozen bge-small + MLP, FEVER gold-evidence): val macro-F1 **0.642**, acc 0.643 vs majority 0.376 (beats majority).
- **The correction replicates with OUR scorer (not NLI):** inflation slope naive **1.69** → corrected **-0.00** (100% reduction); independent evidence still rewarded; rare-refute retained. → the contribution is the *fusion*, not the encoder.

## 3. Real (non-synthetic) dependency cases (item 3)

- On **254** AVeriTeC claims with NATURAL same-source dependency (no perturbation): mean 3.7 nodes → 2.3 effective independent units.
- Corrected beats naive on calibration: ECE 0.405→0.359, Brier 0.975→0.926, overconfidence 0.667→0.619.
- On **37** real AVeriTeC Conflicting/Cherrypicking claims: conflict kept naive 0.757 vs corrected **0.784**.

## 4. Audit + calibration harness (item 4)

- Online intervention macro-F1 (proxy gold action): corrected **0.586** vs naive 0.082.
- Selective prediction (AURC, vacuity-ranked, honest): naive_edl 0.724; oracle_corrected 0.742. Vacuity is a *weak* error-ranker under dependency shift (ρ≈-0.16, -0.23) — consistent with the EDL-faithfulness critiques we cite; we therefore lead with the intervention metric.
- Audit subset for human annotation: `artifacts/results/audit_subset.csv` (600 rows) + `annotation_schema.md`.

## 5. Related-work positioning (item 5)

- `surveys/related-works-positioning.md` (annotated bibliography + novelty boundary + top-3 rebuttals).
- Biggest checked threat **EUQ@ICLR2026** (arXiv 2602.05535) is a *setting mismatch* — single-pass VLM internal features, no multi-source/retrieval/provenance, no dependent-evidence discounting.
- Real neighbors: **Discounted Belief Fusion** (AISTATS 2025, 2412.18024) & subjective-logic discounting (assume the dependence structure is given / symmetric); the **agent-provenance survey** (2606.04990) frames the graph but gives no method. **Our boundary:** recover an *asymmetric, per-edge* dependence structure from the agent's provenance/derivation graph and feed it into conflict-aware evidential fusion — discount dependent support, preserve independent conflict. We do **not** claim faithful epistemic uncertainty.

## 6. Context compression — "compress redundancy, not disagreement" (item 6)

- **83% token reduction** (mean 20.0→3.4 nodes) with corrected verdict preserved **0.918**.
- Conflict retention: community-compress **0.888** vs truncation baseline 0.600 (on 402 conflict traces). Reduction by regime: {'conflict': 0.906, 'healthy': 0.61, 'inflating': 0.955}.

## Tables

### longhorizon.nli.md

# Long-horizon online intervention (nli mode, test)

- intervention accuracy: corrected **0.796** vs naive 0.241
- inflating false-accept rate: corrected **0.000** vs naive 0.984
- inflation-detection AUROC (corrected gap, inflating vs healthy @len20): **0.967**
- inflating time-to-intervene (median prefix): corrected **5** (fires 0.97) vs naive 999 (fires 0.00)
- conflict report rate @len20: corrected **0.417** vs naive 0.020

### real_cases.nli.md

# Real (non-synthetic) dependency cases — AVeriTeC test (nli)

Natural same-source-dependency subset: **254** claims (mean 3.7 evidence nodes → 2.3 effective independent units; 1.4 redundant collapsed).

| metric | naive | corrected |
|---|---|---|
| ECE ↓ | 0.405 | 0.359 |
| Brier ↓ | 0.975 | 0.926 |
| NLL ↓ | 1.751 | 1.648 |
| mean max-prob (overconfidence) ↓ | 0.667 | 0.619 |

AVeriTeC Conflicting/Cherrypicking claims (**37**, real conflict): conflict kept (refute+conflict ≥ support) — naive **0.757** vs corrected **0.784**.

### compression.nli.md

# Context compression — trace prefixes len=20 (nli, test)

- token reduction: **83.1%** (mean 20.0 → 3.4 nodes)
- corrected verdict preserved after compression: **0.918**
- conflict retention (our community-compress): **0.888** vs truncation baseline 0.600 (on 402 conflict traces)
- token reduction by regime: {'conflict': 0.906, 'healthy': 0.61, 'inflating': 0.955}

### audit.nli.md

# Audit + calibration harness (nli, test)

## Selective prediction under dependency stress (AURC ↓, vacuity-ranked)
- naive_edl: AURC **0.724**, error-rate 0.672, vacuity↔error ρ=-0.155
- oracle_corrected: AURC **0.742**, error-rate 0.655, vacuity↔error ρ=-0.231

## Online intervention (proxy gold action, traces)
- macro-F1: corrected **0.586** vs naive 0.082

| action | precision | recall | f1 | support |
|---|---|---|---|---|
| continue | 0.0 | 0.0 | 0.0 | 0 |
| retrieve_independent | 0.622 | 0.96 | 0.755 | 300 |
| block_memory | 0.892 | 0.964 | 0.927 | 1500 |
| report_conflict | 0.393 | 0.417 | 0.405 | 600 |
| accept | 1.0 | 0.733 | 0.846 | 1200 |

Audit subset for human annotation: `artifacts/results/audit_subset.csv` (600 rows) + `annotation_schema.md` (proxy labels now; human labels are a column swap).

## Reproduce
```bash
conda activate aev
bash scripts/run_phase2.sh
```
