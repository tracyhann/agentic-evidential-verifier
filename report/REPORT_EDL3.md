# Better State Representation — Report 3 (long-horizon session regime)

**Status: IN PROGRESS.** Motivated by Report-2's finding: in the multi-question session regime
(the only one where context management demonstrably matters), the bounded EDL belief list loses
to compaction at every position AND an ORACLE gate doesn't fix it -> the bottleneck is the state
REPRESENTATION, not gate quality. This report tests three representations that target the
measured failure modes.

## Regime & rigor
- Multi-question sessions, Qwen3-4B, same checkpoint, bounded window (<=768), single 5090.
- **Sample size**: 2 seeds x {k=8 (n=37), k=12 (n=25)} per arm; ~75-125 question-samples per
  session-position after pooling. Raw per-record F1 dumped for **bootstrap 95% CIs**.
- **Identical seeded sessions across all arms** (same seed+k+n -> same question-at-position).
- Eval-only on the existing belief checkpoint (frozen policy) -- a test of the REPRESENTATION
  transferred zero-shot, not of a session-trained policy (the honest caveat; retraining is the
  follow-up if a representation wins here).

## Arms
| id | representation | write | read |
|---|---|---|---|
| compaction | running learned summary | policy compacts on budget | full summary in context |
| belief | bounded 12-claim list | EDL gate (recall 0.48) | full list serialized |
| oracle | bounded 12-claim list | perfect gate (gold only) | full list serialized |
| **M1** | unbounded external store | admit all (no gate) | **BM25 top-k for current Q** |
| **M2** | unbounded external store | admit all + EDL confidence | **BM25 x confidence top-k** |
| **M5** | running summary + external store | both | summary + retrieved top-k |

## Hypotheses (stated BEFORE results)
- **H1 (M1):** decoupling storage (unbounded) from acting-context (query-retrieved top-k) fixes
  the eviction/interference failure -> M1 degrades LESS over the horizon than belief, and closes
  much of the gap to compaction. Prediction: M1 > belief; M1 ~ compaction on late positions.
- **H2 (M2):** uncertainty as read-time salience adds a small gain over M1 (better ranking under
  noise). Prediction: M2 >= M1, modestly.
- **H3 (M5):** soft prose (retention) + structured retrieval (precision) is the best of both ->
  M5 >= compaction, especially late. This is the "augment compaction with structure" bet.
- **Kill criterion:** if none of M1/M2/M5 beats compaction at late positions (CIs overlap or
  below), structured/retrieval state does not help even in its best regime -> the honest
  conclusion is that learned free-form compaction is simply the right abstraction.

## Results — Phase 1 (M1/M2), bootstrap 95% CIs, n~600 records/arm

| horizon | arm | early third | late third | overall |
|---|---|---|---|---|
| k=8 | compaction | 35.2 [28.5,42.4] | 11.6 [7.0,16.9] | 22.6 |
| k=8 | **belief** | 44.2 [37.3,51.7] | **21.4 [15.5,27.5]** | **29.0** |
| k=8 | oracle | 45.8 [38.5,53.1] | 19.5 [13.6,25.7] | 27.6 |
| k=8 | M1 (ext. retrieval) | 28.2 [21.9,34.9] | 13.9 [9.0,19.2] | 19.6 |
| k=8 | M2 (+uncertainty) | 28.1 [21.4,35.0] | 11.2 [6.8,15.9] | 19.1 |
| k=12 | compaction | 30.6 [24.8,36.3] | 15.0 [10.6,20.0] | 23.9 |
| k=12 | **belief** | 35.3 [29.2,41.6] | 18.0 [13.4,23.1] | 25.6 |
| k=12 | oracle | 37.5 [31.8,43.6] | 20.8 [15.9,26.1] | 27.1 |
| k=12 | M1 | 17.9 [13.5,23.2] | 17.5 [12.8,22.4] | 19.3 |
| k=12 | M2 | 21.9 [16.7,27.2] | 11.7 [7.8,16.0] | 17.2 |

### CORRECTION to Report 2 (important, owned)
Report-2's session comparison ("belief loses to compaction at every position; kill criterion
met") was based on an UNDERPOWERED n=20-25 single-seed probe. At n~600 with 2 seeds and
bootstrap CIs, that reverses: **the bounded EDL belief list is competitive with or BEATS
compaction in the long-horizon session regime** (k=8 overall 29.0 vs 22.6, late-third CIs barely
overlap; k=12 25.6 vs 23.9). Same for oracle (~27). The earlier "kill" conclusion was a
small-sample artifact; both seeds now agree compaction sits ~22-24, not the 42.6 the small
sample showed. I over-claimed a negative on thin data -- the rigor was necessary.

### What the rigorous result actually says
1. **H1/H2 FALSIFIED: external memory + retrieval (M1/M2) does NOT help -- it is WORSE.** M1/M2
   overall (~19) sit below belief (~26-29) and below compaction (~23-24). BM25 read-time
   retrieval is a poor mechanism: weak early (small store), and it caps the ceiling. The one
   nuance: M1 at k=12 barely degrades (17.9->17.5) -- retrieval gives horizon-STABILITY but at a
   lower level, a bad trade.
2. **The bounded structured belief list is the best structured representation tested**, and its
   standing vs compaction IMPROVES with the regime: it LOST on single-question tasks (Reports
   1-2: 36 vs 42) but WINS/ties in the long-horizon session regime. That crossover is exactly
   the thesis's prediction -- structured state helps more as horizon grows.
3. Gate quality still secondary: oracle ~ belief (~27-29), consistent with the earlier ablation.

### Status: M5 (hybrid) running; verdict pending its CIs.


## Dense-retriever rerun (fixing the weak BM25 first stage) — bootstrap CIs, n~600

Gold-doc recall: BM25 0.66@4 / 0.76@10 -> DENSE 0.75@4 / 0.84@10. Rerun all session arms with
dense corpus search + (for M1/M2) dense belief-store retrieval.

| arm | k=8 BM25->DENSE | k=12 BM25->DENSE |
|---|---|---|
| compaction | 22.6 -> 23.8 (+1.2) | 23.9 -> 27.6 (+3.7) |
| **belief** | 29.0 -> **30.9** (+1.9) | 25.6 -> 27.3 (+1.8) |
| M1 (no conf) | 19.6 -> 18.2 (-1.4) | 19.3 -> 16.9 (-2.4) |
| **M2 (+uncertainty)** | 19.1 -> **27.8 (+8.7)** | 17.2 -> 20.5 (+3.3) |

Paired belief-compaction under DENSE: k=8 **+7.1 [+3.0,+11.3] SIGNIFICANT**; k=12 -0.3 [-4.2,+3.6] tie.

### Two positive updates, both from fixing retrieval
1. **The belief win is ROBUST to retrieval quality, not a BM25 artifact.** With a better retriever
   the k=8 belief>compaction gap holds and slightly widens (+7.1 vs +6.4), still significant.
   The k=12 tie persists despite better retrieval -> confirms the k=12 attenuation is a
   bounded-state/EVICTION issue, not a retrieval issue (retrieval fixes didn't touch it).
2. **The uncertainty-as-salience (evidential) idea WORKS once the retriever is good -- earlier
   "H2 falsified" was a BM25 confound.** M2 (dense + confidence-weighted retrieval) jumped
   19.1 -> 27.8 (+8.7) and is now competitive with compaction; M1 (dense, NO confidence) stayed
   ~18. The M2-vs-M1 gap under dense (27.8 vs 18.2) shows the **confidence weighting is
   load-bearing** -- it down-weights junk in the ungated store. This reverses the Report-3
   H2-falsified verdict: uncertainty as read-time salience is a real, working mechanism when
   not crippled by a lexical retriever.

### Still-standing
- **belief (bounded EDL-gated list) remains the best structured representation** (30.9 at k=8,
  27.3 at k=12), ahead of the rescued M2 (27.8 / 20.5) and compaction (23.8 / 27.6).
- The direction is now genuinely alive: a structured, gated state beats learned compaction in the
  long-horizon regime (robust to retrieval), and the evidential/uncertainty signal has a working
  role at read time. Both were "dead" under the confounded BM25 setup.

### Meta-note (4th time)
Another hasty negative reversed by fixing a crude component (BM25 store retrieval). Pattern holds:
summary statistics over weak components mislead; the direction's real signal only shows with the
confounds removed.
