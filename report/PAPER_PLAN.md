# Paper Plan — Write-up of the Evidential Gated Belief-State study

*Companion to `MASTER_REPORT.md` (experiment results) and `REPORT_EDL4.md` (detailed running log).
This doc covers the **publication write-up** only — no new experiments. The science is complete; this
is assembly and framing.*

---

## What this step is

Turn the completed experimental arc into a research paper. Requires **zero new compute** (that's why it
ranks ahead of the experiment steps P1–P5 on effort). The results, statistics, ablations, and the
honest negative result are all in hand and documented.

---

## Thesis and contributions (all already evidenced)

- **Working title:** *Bounded, Poison-Robust Agent Memory via Evidential Gating*
- **Three claims:**
  1. An EDL-gated bounded belief state **matches** RL summary-compaction on clean accuracy (parity,
     robust across F1 / EM / lenient / LLM-judge).
  2. …at **lower, bounded context cost + zero summarization compute + full answer coverage**.
  3. …with **significantly better corpus-poisoning robustness** (−8.7 SIG lie-adoption) — the headline.
- **Plus a delimited negative result:** the clean-accuracy ceiling is architectural (a synthesis
  deficit that survived four independent attempts to break it). A well-bounded negative is a strength.

---

## Section-by-section source map

| Paper section | Source (already done) |
|---|---|
| Intro / motivation | MASTER_REPORT §1.1 |
| Method (architecture) | §1 — atomizer, EDL cascade, belief state, acting loop, training |
| Experimental setup | §2 — task, k=16, metrics, paired stats |
| Main result (parity + context cost) | §3.1 + §3.3 (metric debiasing) |
| **Robustness (headline)** | §3.4 poison |
| Ablations | §3.1 (RL load-bearing, reward-hack), §3.5 (representation) |
| Fairness / rigor | §3.2 — foreground as a strength, not hide |
| Negative result (accuracy ceiling) | §3.6 answer-gate + §3.7 four attempts |
| Limitations / future work | §5 + §6 |

---

## What writing actually requires (real to-do list)

"Low effort" = no compute, but a good paper still needs:

1. **Figures (the main lift):**
   - Context-cost-by-position curve (belief flat ~590 vs summary/FIFO exploding to 1817/3646) — the
     most visually compelling result.
   - Poison-adoption bar chart with 95% CIs (belief 10.7% vs compaction 19.4%, committed answers).
   - Main results table (6 arms) + the by-position degradation curve.
   - *All plottable from the run data still on disk (`runs_4b/edl4/*.json`, `runs_4b/poison_k16/`).*
2. **Related work:** CompactionRL; external-memory / retrieval-augmented agents; PoisonedRAG and
   misinformation-robustness; evidential deep learning (Dirichlet uncertainty).
3. **Frame the negative well:** position the synthesis-deficit ceiling as "we establish what bounded
   gated memory *can and can't* do," not as a buried failure.
4. **Reproducibility appendix:** the 4B-on-32GB recipe (freeze 10 layers, PagedAdamW8bit, two-pass
   residency), seeds, EDL-head provenance (`SingleBicycle/aev-edl-heads`), 60-step budget.
5. **Caveats to state up front:** single task (HotpotQA-distractor); self-judge caveat on the LLM-judge
   metric; frozen pretrained heads; modest step budget.

---

## Scope / venue

- **Workshop paper / tech report:** ~1–2 days of writing from the material as-is.
- **Full conference paper:** fold in **P1** first (harden robustness: multi-attack + defended baseline
  + k=32). A single-attack robustness result is the main thing a reviewer would push on; P1 is what
  upgrades this from "solid workshop paper" to "conference-ready." (P1 lives in `MASTER_REPORT.md §6`.)

---

## Immediate next actions when we start writing

1. Generate the three figures from `runs_4b/` data (self-contained plotting script).
2. Draft abstract + intro + method into `PAPER_DRAFT.md`.
3. Decide target (workshop now vs. conference after P1).
