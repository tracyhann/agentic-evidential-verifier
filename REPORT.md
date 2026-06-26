# Reporting guide — what each result table shows & how to present it

This is the presentation companion to `RESULTS.md` (phase 1) and
`RESULTS_PHASE2.md` (phase 2). All numbers below are the realistic **NLI**-local-
scorer, **test** split, post-verification (the gold-stance leakage and the conflict
double-count are fixed). Regenerate everything with `scripts/run_all.sh` then
`scripts/run_phase2.sh`. The submission-grade main table is auto-generated to
`artifacts/tables/main_table.nli.tex` (`python -m aev.latex_table`).

## Metric glossary (what reviewers will ask)

| Metric | Meaning | Good |
| --- | --- | --- |
| `inflation_slope` | how fast Dirichlet concentration S grows as you duplicate evidence | ↓ ≈ 0 |
| `copy_inv_S` | |S(duplicate×10) − S(clean)| | ↓ |
| `deriv_inflation` | residual inflation from paraphrase/memory/intermediate/untagged | ↓ |
| `independent_slope` | how fast S grows with genuinely **independent** evidence | ↑ (positive = not over-discounted) |
| `conflict_preserve` / `overconf_support` | many duplicate supports + 1 refute: keep refute / avoid confident support | ↑ / ↓ |
| `ECE/Brier/NLL` | calibration / probability quality | ↓ |
| AUROC, false-accept | online inflation detection / wrong "accept" on inflating traces | ↑ / ↓ |

## The story arc (use this order)

1. **The problem is real.** Naive EDL inflates with duplicates and gets
   overconfident (Table 1, `naive_edl` row; per-family calibration); and it is
   real in actual agent traces (tau-bench: 61% of trajectories carry dependency).
2. **We fix the mechanism.** Provenance-corrected, conflict-aware fusion drives
   the inflation slope 6.18 → ≈0 (~100%, p<0.001) while still rewarding
   independent evidence (slope 6.31) and preserving the lone refute (Table 1 + 2).
3. **It is not trivial dedup.** Every baseline collapses on one axis — source
   dedup misses derivatives (deriv 6.18 = naive), semantic dedup destroys
   independent evidence (indep slope 0.80), provenance-only misses untagged
   paraphrase (deriv 2.21). Only ours passes all (Table 1).
4. **It is realistic, not oracle-only.** A learned dependency estimator on
   leakage-free features (type-F1 0.80) matches the oracle downstream.
5. **It scales to long horizons.** On running traces the naive verifier wrongly
   accepts inflating traces 98% of the time (ours 0%), detects inflation online
   (AUROC 0.97), and intervenes by prefix 5.
6. **Honest boundaries.** Gold mode is an idealized upper bound; selective-risk
   (AURC) is not better for us; tau-bench real inflation is modest. We disclose all.

## Headline numbers (quote-ready)

- Inflation slope **6.18 → ≈0** (~100% reduction, paired-bootstrap p<0.001); independent-evidence slope stays **6.31**.
- Semantic dedup controls duplicates but crushes independent corroboration: independent slope **0.80** vs ours **6.31** → *similarity ≠ dependence*.
- Rare-refute retention: naive collapses **0.33 → 0.10** as duplicate support grows; ours flat at **0.38**.
- Calibration under dependency shift: naive ECE climbs **0.31 → 0.50** with duplicate count; ours flat at **0.30**.
- Long-horizon: naive false-accepts inflating traces **98%**; ours **0%**; online inflation AUROC **0.97**; intervenes by prefix **5**.
- Real traces: **61%** of 1,980 tau-bench trajectories contain evidence dependency (naive over-counts grounding up to **1.73×**).
- Real AVeriTeC same-source subset (254 claims, no perturbation): ECE **0.405 → 0.359**, Brier **0.975 → 0.926**, overconfidence **0.667 → 0.619**.
- Learned dependency estimator: type macro-F1 **0.80**, same-community F1 **0.98**, D MAE **0.015** (leakage-free).
- Compression: **83%** token reduction with corrected verdict preserved (**0.92**) and conflict retained (**0.89** vs truncation 0.60).

## Figure / table map for a paper or slides

| Slot | Artifact |
| --- | --- |
| Main table | `artifacts/tables/main_table.nli.tex` (8 systems × 6 decisive columns) |
| Fig 1 | `artifacts/figures/fig1_duplicate_concentration.nli.png` (naive inflates, ours flat) |
| Fig 2 | `artifacts/figures/fig4_rare_refute_retention.nli.png` (rare refute preserved) |
| Fig 3 | `artifacts/figures/fig5_calibration_by_family.nli.png` (calibration under shift) |
| Fig 4 | `artifacts/figures/p2_fig1_longhorizon.nli.png` (online inflation + interventions) |
| Fig 5 | `artifacts/figures/p2_fig2_taubench.png` (real-trace inflation) |
| Appendix | learned-dep ablations, compression, audit, `feature_access.md` |

## Honesty checklist (say these, pre-empt reviewers)

- "We report corrected **evidence mass + calibration**, not faithful epistemic uncertainty" (cites Bengs/Jürgens/MIRAGE).
- Gold mode = idealized upper bound (per-node stance derived from the verdict); **NLI mode is the primary result**.
- AVeriTeC numbers are on a **custom re-split** (official test unlabeled), not the leaderboard.
- Selective-risk (AURC) is **not** better for us under dependency shift — we lead with the intervention metric instead.
- Novelty boundary (`surveys/related-works-positioning.md`): we recover an **asymmetric, per-edge** dependence structure from the agent's provenance graph; subjective-logic / Discounted Belief Fusion assume the structure is given; EUQ@ICLR2026 is a single-pass VLM setting with no multi-source provenance.
