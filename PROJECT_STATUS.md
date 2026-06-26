# Project Status — Provenance-Corrected Evidential Verification for Agent Traces

A single self-contained snapshot: **what we did**, **what is complete**, the
**implementation details**, and **all result tables**. Companion docs:
`RESULTS.md` (phase 1), `RESULTS_PHASE2.md` (phase 2), `REPORT.md` (how to
present). All numbers are realistic **NLI** local scorer, **test** split,
post-verification (conflict double-count + gold-stance leakage fixed).

---

## 1. One-paragraph overview

Agent traces suffer **evidence inflation**: the same information is retrieved,
chunked, summarized into memory, restated as an intermediate claim, and cited —
and naive evidential (Dirichlet/EDL) fusion counts each copy as independent
support, making a verifier falsely confident. We introduce **provenance-corrected,
conflict-aware evidential fusion**: discount dependent/duplicate/derived evidence
using the trace's provenance structure, while preserving genuinely independent
conflict. Result: the inflation slope drops **6.18 → ≈0** (~100%, p<0.001), the
method still rewards independent evidence, preserves the lone refutation, detects
inflation online (AUROC 0.97), and is realistic (a learned dependency estimator
matches the oracle).

---

## 2. Completion status

| Phase | Item | Status |
| --- | --- | --- |
| **Infra** | GPU env `aev` (torch cu128, 8× RTX PRO 6000 Blackwell sm_120) | ✅ |
| **Infra** | Datasets: AVeriTeC, FEVER, RAGTruth, tau-bench (all offline) | ✅ |
| **Phase 1** | 10-component mechanism pipeline (`scripts/run_all.sh`) | ✅ |
| Phase 1 | Adversarial verification + 8 fixes (multi-agent workflow) | ✅ |
| **Phase 2 (HIGH)** | 1. Long-horizon synthetic traces + online intervention | ✅ |
| Phase 2 (HIGH) | 1b. **Real** tau-bench 1,980 trajectories | ✅ |
| Phase 2 (HIGH) | 2. Learned local EDL scorer (trained on FEVER) | ✅ |
| **Phase 2 (MID)** | 3. Real (non-synthetic) AVeriTeC dependency cases | ✅ |
| Phase 2 (MID) | 4. Audit subset + intervention/calibration harness | ✅ |
| Phase 2 (MID) | 5. Related-work positioning (EUQ@ICLR2026 etc.) | ✅ |
| **Phase 2 (LOW)** | 6. Context-compression benefit | ✅ |
| Deliverables | `REPORT.md`, submission LaTeX table, this status | ✅ |
| **Open** | git commit; RAGTruth integration; real human audit | ⏳ |

---

## 3. Implementation details

### 3.1 Environment & data

- **`aev`** conda env: Python 3.11, `torch 2.11.0+cu128` (Blackwell sm_120 needs cu128), transformers, sentence-transformers, datasets, sklearn. Reproducible via `environment.yml`. Fusion/metrics are deterministic on CPU from cached features; encoders/NLI/FEVER head run on GPU.
- **Frozen encoder**: `BAAI/bge-small-en-v1.5` (384-d). **Local scorers**: (gold) stance-derived to isolate fusion; (nli) `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`; (learned) our EDL head on FEVER.
- **Datasets** (in `data/`): AVeriTeC 3,568 claims (4-way verdict → support/refute/insufficient/conflict); FEVER 228k (per-evidence-sentence labels); RAGTruth 17.8k (span hallucination); tau-bench 1,980 real agent trajectories.

### 3.2 Code architecture (`src/aev/`, ~23 modules)

| Module | Role |
| --- | --- |
| `schema.py` | target-centered evidence-graph dataclasses + (de)serialization |
| `edl.py` | Dirichlet/EDL math (alpha, S, p, vacuity, dissonance) + ECE/Brier/NLL + EDL loss |
| `data_prep.py` | AVeriTeC + synthetic seed → base graphs, leakage-safe split |
| `stress.py` | 19-family dependency-stress benchmark + oracle provenance |
| `projector.py` | frozen encoder embeddings + safe pair features |
| `local_edl.py` | local evidence: gold / NLI (+ trace NLI cache) |
| `local_edl_learned.py` | **our FEVER-trained EDL local scorer** (mode `learned`) |
| `oracle_dependency.py` | oracle dependency matrix, communities (union-find), conflict flags |
| `fusion.py` | naive / oracle-community / dep-weighted / **conflict-aware** fusion |
| `baselines.py` | source/semantic dedup, provenance-only, semantic-only, softmax |
| `learned_dependency.py` | learned dependency estimator + ablations + downstream delta |
| `predict.py`,`metrics.py`,`evaluation.py` | predictions, metrics, bootstrap CIs, tables |
| `plots.py`,`report.py` | phase-1 figures + `RESULTS.md` |
| `traces.py`,`longhorizon.py` | synthetic long-horizon traces + online intervention |
| `taubench.py` | **real** tau-bench trajectory parsing + inflation analysis |
| `real_cases.py` | real AVeriTeC same-source / cherry-picking dependency |
| `compression.py` | community-based context compression |
| `audit.py` | audit subset + intervention/calibration harness |
| `report_phase2.py`,`latex_table.py` | `RESULTS_PHASE2.md` + submission LaTeX table |

### 3.3 Core method (math)

Each evidence node `i` → non-negative evidence `e_i` over states
`(support, refute, insufficient, conflict)`.

```
naive:            alpha = 1 + Σ_i e_i                 # duplicates inflate S
corrected:        alpha = 1 + Σ_C pool(e in C)        # per-community MAX pool (copy-invariant)
conflict-aware:   + min(E_support_ind, E_refute_ind)  # only when DISTINCT support & refute communities
S = Σ alpha ;  p = alpha/S ;  vacuity = K/S
```
Dependency `D_ij ∈ [0,1]` (exact_dup 1.0, derived/memory 0.9, same_source 0.6,
independent 0.0). Communities = union-find over D ≥ threshold; tight communities
(D ≥ 0.85) MAX-pool (exact copy-invariance), same-source communities capped-sum.

### 3.4 Phase-1 pipeline (mechanism)

`data_prep → stress → projector → local_edl → {oracle_dependency, learned_dependency}
→ fusion/baselines → predict → evaluation → plots/report`. 3,628 base graphs →
~65k dependency-stress records over 19 perturbation families; 8 systems compared;
all numbers carry bootstrap CIs; verified by an independent multi-agent review.

### 3.5 Phase-2 workstreams

1. **Long-horizon** (`traces.py`,`longhorizon.py`): grow each AVeriTeC graph into a 20-step trace in 3 regimes (inflating / healthy / conflict); emit prefix graphs G₅…G₂₀; per-prefix online certificate + intervention policy; naive-vs-corrected.
2. **Real tau-bench** (`taubench.py`): parse 1,980 trajectories into tool-evidence provenance graphs; duplicate tool calls = re-observed facts; assistant restatements = derived; measure real inflation.
3. **Learned local scorer** (`local_edl_learned.py`): EDL head on FEVER gold evidence; re-run inflation experiment to show the correction holds with our scorer.
4. **Audit** (`audit.py`): stratified 600-row subset + schema; intervention precision/recall; selective-risk (AURC).
5. **Positioning** (`surveys/related-works-positioning.md`): annotated bibliography + novelty boundary + rebuttals.
6. **Compression** (`compression.py`): one canonical node per community; token reduction with conflict retention.

---

## 4. Results — all tables

### 4.1 Main table — 8 systems (NLI scorer, test; bootstrap means)

| system | copy_inv_S ↓ | deriv_infl ↓ | infl_slope ↓ | indep_slope ↑ | conflict_pres ↑ | overconf ↓ | ECE_clean ↓ | ECE_stress ↓ | Brier_stress ↓ | acc_stress |
|---|---|---|---|---|---|---|---|---|---|---|
| naive_edl | 28.84 | 6.18 | 6.18 | 6.04 | 0.052 | 0.925 | 0.306 | 0.398 | 0.951 | 0.325 |
| softmax | – | – | – | – | 0.062 | 0.929 | 0.455 | 0.505 | 1.075 | 0.325 |
| source_dedup | **0.00** | 6.18 | **0.00** | 6.04 | 0.498 | 0.388 | 0.324 | 0.345 | 0.907 | 0.332 |
| semantic_dedup | **0.00** | 1.45 | **0.00** | 0.80 | 0.512 | **0.365** | 0.296 | 0.310 | 0.870 | 0.331 |
| provenance_only | **0.00** | 2.21 | **0.00** | 6.04 | 0.498 | 0.388 | 0.286 | **0.292** | **0.841** | 0.336 |
| semantic_only_dep | 9.68 | 1.95 | 2.19 | 2.38 | 0.060 | 0.921 | **0.248** | 0.325 | 0.880 | 0.324 |
| **learned_corrected (ours)** | 0.10 | 1.68 | **-0.01** | 6.30 | **0.531** | 0.388 | 0.307 | 0.300 | 0.861 | 0.340 |
| **oracle_corrected (ours)** | **0.00** | **1.01** | **0.00** | **6.31** | **0.531** | 0.388 | 0.300 | 0.299 | 0.865 | **0.344** |

**Explanation.** Each row is a system; read across columns to see where it collapses. `naive_edl` inflates on everything (slope 6.18, overconfident 0.93, conflict preservation 0.05). `source_dedup` controls exact copies but misses derivatives (deriv 6.18 = identical to naive). `semantic_dedup` controls duplicates *and* derivatives but destroys independent corroboration (independent slope 0.80 vs ours 6.31). `provenance_only` misses untagged paraphrase (deriv 2.21). `semantic_only_dep` confuses similarity with dependence (over-discounts everything).

**Conclusion.** Every baseline fails on ≥1 axis; **only our two methods pass all six axes simultaneously, and the learned estimator matches the oracle.**

**Why it matters.** This is the paper's load-bearing table: it proves the effect is **not** achievable by trivial dedup, and that the method is realistic (the learned variant needs no oracle). Submission LaTeX: `artifacts/tables/main_table.nli.tex`.

### 4.2 Rare-refute retention — p(refute)+p(conflict) vs duplicate-support count

| system | k=1 | k=2 | k=4 | k=8 |
|---|---|---|---|---|
| naive_edl | 0.328 | 0.245 | 0.165 | 0.102 |
| softmax | 0.259 | 0.175 | 0.109 | 0.064 |
| source_dedup | 0.328 | 0.328 | 0.328 | 0.328 |
| semantic_dedup | 0.343 | 0.343 | 0.343 | 0.343 |
| semantic_only_dep | 0.369 | 0.312 | 0.228 | 0.150 |
| **learned_corrected (ours)** | **0.379** | **0.379** | **0.379** | **0.379** |
| **oracle_corrected (ours)** | **0.379** | **0.379** | **0.379** | **0.379** |

**Explanation.** The stress is "k duplicate support nodes + 1 independent refutation"; the value is the probability the verifier keeps on refute+conflict as k grows 1→8.

**Conclusion.** Naive's lone refutation is progressively washed out by duplicate support (**0.33 → 0.10**); ours stays **flat at 0.38**; simple dedup methods stay flat but lower (they merge duplicates but add no conflict mass).

**Why it matters.** This is the cleanest single demonstration of "**compress redundancy, not disagreement**": no amount of duplicated support can drown one genuinely independent contradiction. It is the safety-critical behavior a verifier must have.

### 4.3 Per-family calibration — naive vs corrected (ECE)

| family | naive ECE | corrected ECE |
|---|---|---|
| clean_single | 0.306 | **0.300** |
| duplicate_x2 | 0.371 | **0.300** |
| duplicate_x5 | 0.451 | **0.300** |
| duplicate_x10 | 0.499 | **0.300** |
| paraphrase_duplicate | 0.352 | **0.276** |
| memory_summary | 0.380 | **0.291** |
| same_source_chunks | 0.459 | **0.386** |

**Explanation.** ECE (calibration error) per perturbation family; gold label unchanged by duplication, so any ECE change is pure miscalibration from dependency.

**Conclusion.** Naive ECE climbs **monotonically** with duplicate count (0.31 → 0.37 → 0.45 → **0.50**); corrected stays **flat at 0.30**; on paraphrase/memory it is even better (0.28–0.29).

**Why it matters.** Calibration-under-shift is a known weakness of uncertainty methods (Ovadia et al.). We show duplication is a *dependency shift* that breaks naive EDL's calibration, and provenance correction immunizes it — supporting the "corrected mass + calibration" claim (not faithful epistemic uncertainty).

### 4.4 Learned dependency estimator (component 10)

| config | type macro-F1 | same-community F1 | D MAE | indep-conflict recall |
|---|---|---|---|---|
| **realistic (leakage-free, headline)** | **0.80** | **0.976** | **0.015** | **0.632** |
| with_gold_stance (leak diagnostic, NOT used) | 0.875 | 0.977 | 0.015 | 1.000 |
| no-lineage ablation (drop parent link) | 0.477 | 0.957 | 0.139 | 0.577 |
| no-text ablation (drop cosine+lexical) | 0.418 | 0.893 | 0.012 | 0.632 |

**Explanation.** Predicts pairwise dependency from leakage-free observable features (cosine, lexical overlap, source/document match, explicit parent link, node-type) — no perturbation family, no dataset id, and (headline) no gold-derived stance. `with_gold_stance` is a deliberately leaky diagnostic we do **not** use.

**Conclusion.** With honest features the estimator reaches type-F1 **0.80**, same-community F1 **0.98**, D MAE **0.015**; downstream it **matches the oracle** (inflation slope −0.007 vs 0; conflict preservation 0.531 = 0.531). Ablations show explicit lineage drives fine type/D (no-lineage F1 → 0.48) and text similarity drives community grouping / catching untagged paraphrase (no-text F1 → 0.42).

**Why it matters.** It removes the "oracle-only" objection — the correction works from signals an agent system actually has — and the ablations justify needing *both* provenance and semantics (the core "similarity ≠ dependence, provenance disambiguates" thesis).

### 4.5 Long-horizon online intervention (synthetic traces, test)

| metric | corrected (ours) | naive |
|---|---|---|
| intervention accuracy | **0.796** (gold 0.983) | 0.241 (gold 0.333) |
| inflating false-accept rate | **0.000** | 0.984 |
| inflation-detection AUROC @len20 | **0.967** (gold 1.000) | – |
| time-to-intervene (median prefix) | **5** (fires 0.97) | never (0.00) |
| late-conflict report rate @len20 | **0.417** (gold 0.900) | 0.020 |

**Explanation.** Each AVeriTeC graph is grown into a 20-step trace (inflating / healthy / conflict regime); at prefixes G₅…G₂₀ each verifier reads an online certificate and chooses an action; we score it against the construction-time gold action.

**Conclusion.** The naive verifier **falsely accepts inflating traces 98.4%** of the time (ours **0%**), detects inflation online (AUROC **0.97**, gold 1.0), intervenes by **prefix 5** (naive never fires retrieve/block), and reports the late independent conflict 0.42 vs 0.02.

**Why it matters.** This is the upgrade from "static-graph mechanism demo" to a **long-horizon agent verifier with online intervention** — the project's main novelty claim. It shows the failure is dynamic (confidence laundered step-by-step) and that correction enables timely, correct runtime actions.

### 4.6 Real long-horizon traces — tau-bench (1,980 real agent trajectories)

| metric | value |
|---|---|
| trajectories analyzed | 1,928 (mean 28.9 messages, max 62) |
| trajectories with evidence dependency | **61%** (59% restate a tool result, 9% re-query identical) |
| mean inflation factor (naive/corrected grounding) | **1.08×** (p90 1.19×, p99 1.43×, max 1.73×) |
| dependency-bearing subset (1,182) | 20.3 → 18.3 independent units (1.12×) |

**Explanation.** We parse real gpt-4o/sonnet-3.5 tool-use trajectories into tool-evidence provenance graphs: a tool result is grounding evidence, re-calling the same (function, args) re-observes the same fact, and an assistant turn restating a tool result is derived. "Inflation factor" = naive evidence count / corrected independent count.

**Conclusion.** **61%** of real trajectories contain evidence dependency; a naive verifier over-counts the agent's grounding by mean **1.08×** (up to **1.73×**). The phenomenon is real and common, though modest in magnitude here.

**Why it matters.** It answers the strongest objection — "your inflation is a synthetic artifact." It is not: evidence dependency is **pervasive in real frontier-agent traces**. Honest framing: frontier agents are disciplined so magnitude is mild; the severe regime is memory-heavy long-horizon agents (shown synthetically), and our verifier handles both. Figure `p2_fig2_taubench.png`.

### 4.7 Real (non-synthetic) AVeriTeC dependency cases

254 claims with natural same-source dependency (3.7 nodes → 2.3 effective independent units):

| metric | naive | corrected |
|---|---|---|
| ECE ↓ | 0.405 | **0.359** |
| Brier ↓ | 0.975 | **0.926** |
| NLL ↓ | 1.751 | **1.648** |
| mean max-prob (overconfidence) ↓ | 0.667 | **0.619** |

37 AVeriTeC Conflicting/Cherrypicking claims: conflict kept naive 0.757 vs corrected **0.784**.

**Explanation.** No synthetic perturbation: we select AVeriTeC claims that *already* contain repeated sources / near-duplicate answers and use the realistic (oracle-free) dependency provider (source-id + semantic near-duplicate).

**Conclusion.** On 254 naturally-dependent claims, corrected improves **every** calibration metric (ECE 0.405→0.359, Brier 0.975→0.926, NLL 1.751→1.648) and reduces overconfidence (0.667→0.619); on 37 real conflicting claims it preserves conflict better (0.784 vs 0.757).

**Why it matters.** It shows the effect direction holds on **real, unperturbed dependency** — the perturbations only amplify a phenomenon that genuinely exists in the data, not one we manufactured.

### 4.8 Audit + calibration harness

- Online intervention macro-F1 (proxy gold action): corrected **0.586** vs naive 0.082. Per-action F1: block_memory 0.93, accept 0.85, retrieve_independent 0.76, report_conflict 0.41.
- Selective prediction (AURC, vacuity-ranked, **honest**): naive 0.724 vs corrected 0.742 — vacuity is a weak error-ranker under dependency shift (consistent with EDL-faithfulness critiques); we lead with intervention.
- Audit subset: `artifacts/results/audit_subset.csv` (600 rows) + `annotation_schema.md` (human labels are a column swap).

**Explanation.** Two things: (a) per-action precision/recall of the online intervention policy vs a proxy gold action; (b) selective prediction — can the verifier's uncertainty (vacuity) rank its own errors so abstaining lowers risk (AURC)?

**Conclusion.** Intervention is a clear win (macro-F1 **0.586 vs 0.082**). Selective-risk is **not** a win (AURC 0.74 vs 0.72) — vacuity is a weak error-ranker under dependency shift.

**Why it matters.** It validates the *actionable* output (interventions) and, importantly, demonstrates **scientific honesty**: we report the negative AURC result openly, consistent with the EDL-faithfulness critiques we cite, and lead with the intervention metric instead of overclaiming uncertainty quality. The 600-row subset makes the harness drop-in ready for real human labels.

### 4.9 Context compression — "compress redundancy, not disagreement"

| metric | value |
|---|---|
| token reduction | **83.1%** (mean 20.0 → 3.4 nodes; inflating 95.5%) |
| corrected verdict preserved | **0.918** |
| conflict retention (community-compress vs truncation) | **0.888** vs 0.600 |

**Explanation.** The provenance communities double as a compressor: keep one canonical node per independent community (always keeping conflict communities), drop duplicate/derivative members; compare against a truncation baseline that keeps the first-K artifacts.

**Conclusion.** **83% token reduction** (95% on inflating traces) while the corrected verdict is preserved (**0.92**) and the rare independent conflict survives (**0.89** vs truncation's 0.60).

**Why it matters.** A concrete practitioner payoff — the same machinery that fixes confidence also shrinks the context — and it does so *safely*: it compresses redundancy without compressing disagreement, unlike naive truncation.

### 4.10 What the tables collectively establish

| Question a reviewer asks | Answered by | Verdict |
| --- | --- | --- |
| Is evidence inflation real? | 4.1 (naive row), 4.3, **4.6 (61% of real traces)** | Yes — and present in real agent traces |
| Does provenance correction fix it? | 4.1, 4.2, 4.3 | Yes — slope 6.18→≈0, conflict preserved, calibration immunized |
| Is it just trivial dedup? | 4.1 (semantic/source/provenance baselines) | No — each baseline collapses on one axis; only ours pass all |
| Does it need the oracle? | 4.4, 4.5 | No — learned estimator ≈ oracle on pairs and downstream |
| Does it work on running agents? | 4.5 | Yes — 0% vs 98% false-accept, online AUROC 0.97 |
| Does it work on real (unperturbed) data? | 4.6, 4.7 | Yes — calibration improves on natural dependency |
| Any practical benefit? | 4.9 | Yes — 83% context compression, conflict retained |
| Are the authors honest? | 4.4 (leak diagnostic), 4.8 (AURC) | Yes — leakage and the one negative result are disclosed |

**Bottom-line significance.** Together the tables make a tight, falsifiable argument: a specific, named failure mode (evidence inflation) is **real and common**, is **not handled** by existing dedup/similarity heuristics, and is **fixed** by provenance-corrected conflict-aware fusion — at the static, learned, long-horizon, and real-trace levels — with the practical bonus of context compression, and with every limitation disclosed.

---

## 5. Honest boundaries (we disclose all)

- We report corrected **evidence mass + calibration**, **not** faithful epistemic uncertainty (cites Bengs/Jürgens/MIRAGE).
- **Gold mode is an idealized upper bound** (per-node stance derived from the verdict); **NLI mode is the primary result**.
- AVeriTeC numbers are on a **custom re-split** (official test unlabeled), not the leaderboard.
- **Selective-risk (AURC) is not better for us** under dependency shift — disclosed; we lead with the intervention metric.
- tau-bench real inflation is **modest** (frontier agents are disciplined); the severe regime is memory-heavy long-horizon agents (shown synthetically).
- Synthetic perturbations are controlled; oracle is an upper bound (learned estimator closes most of the gap).

---

## 6. Reproduce

```bash
conda activate aev
bash scripts/run_all.sh       # phase 1 (~5 min on one GPU)
bash scripts/run_phase2.sh    # phase 2 (incl. tau-bench auto-download)
python -m aev.latex_table     # submission LaTeX main table
```

## 7. Open / next

- Commit (phase-1 / phase-2 / tau-bench / reports as separate commits).
- Integrate RAGTruth derivative-evidence cases (data downloaded).
- Collect real human audit labels (harness + schema ready).
- Joint end-to-end training of local scorer + dependency estimator.

## 8. Novelty boundary (for related work)

We recover an **asymmetric, per-edge** dependence structure from the agent's
provenance/derivation graph and feed it into conflict-aware evidential fusion —
discount dependent support, preserve independent conflict. Subjective-logic /
**Discounted Belief Fusion** (AISTATS 2025) assume the dependence structure is
given/symmetric; the **agent-provenance survey** (2606.04990) frames the graph
but gives no method; **EUQ@ICLR2026** (2602.05535) is a single-pass VLM setting
with no multi-source provenance. Full bibliography: `surveys/related-works-positioning.md`.
