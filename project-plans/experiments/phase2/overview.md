# Phase 2 — From mechanism demo to long-horizon agent verifier

The 06-24 first experiment proved the **mechanism**: provenance-corrected,
conflict-aware evidential fusion removes evidence-mass inflation under controlled
dependency stress, stays sensitive to independent evidence, and preserves
independent conflict (naive inflation slope 6.18 → ours ≈0, p<0.001; learned
dependencies ≈ oracle). Phase 2 turns that geodesic foundation into the paper's
full story and hardens it against reviewers.

## Workstreams

| # | Pri | Workstream | Folder | Turns the claim into | Reviewer threat it closes |
| - | --- | ---------- | ------ | -------------------- | ------------------------- |
| 1 | HIGH | Long-horizon traces: prefix graphs + online intervention | `01-long-horizon-traces` | "trace verifier", not "static dedup" | "this is just dedup on a toy graph" |
| 2 | HIGH | Learned local EDL scorer (end-to-end, trained by us) | `02-learned-local-edl` | local+fusion both learned | "is it the off-the-shelf NLI doing the work?" |
| 3 | MID | Real (non-synthetic) dependency cases | `03-real-dependency-cases` | effect exists in real data | "perturbations are too clean" |
| 4 | MID | Audit subset + calibration of interventions | `04-audit-calibration` | intervention policy is validated | "interventions have no ground truth" |
| 5 | MID | Related-work positioning (EUQ@ICLR2026 etc.) | `05-related-work-positioning` | crisp novelty boundary | "EUQ / EDL already did this" |
| 6 | LOW | Context-compression benefit | `06-context-compression` | practical payoff | "why should a practitioner care?" |

## Sequencing & dependencies

```
05 (positioning)   ── independent, run first (research agent)
recon (data)       ── independent, informs 1,2,3
01 long-horizon   ─┐
02 learned-local  ─┤── core new results; 02 feeds a stronger local scorer into 01
03 real-cases     ─┘
04 audit          ── consumes 01/03 outputs (interventions to audit)
06 compression    ── reuses 01 communities (cheap add-on)
```

## Data strategy (no external LLM API keys on this box)

- **Long-horizon traces**: primary source is **deterministic synthetic memory/tool
  traces generated from existing AVeriTeC target graphs** (retrieve → chunk →
  summarize-to-memory → reuse-as-intermediate-claim → cite-in-answer → optional
  tool-result reuse). This is exactly the inflation chain from `overview.md §6.2`
  and needs no hosted LLM. τ-bench / WebArena static task structure is added only
  if the recon agent finds it usable offline; their live rollouts are out of scope here.
- **Learned local scorer**: train an EDL head on **FEVER** sentence-level
  support/refute/NEI (real per-evidence labels) + AVeriTeC, replacing the NLI model.
- **Real dependency**: AVeriTeC `Conflicting Evidence/Cherrypicking` claims and
  same-`source_id` repeated QA answers (natural same-source dependency); RAGTruth
  derivative/ungrounded spans if downloadable.

## Success criteria (phase 2)

| Workstream | Phase-2 pass condition |
| ---------- | ---------------------- |
| 1 | Prefix-level inflation detection + correct online action vs naive, on traces of length ≥ 20 |
| 2 | Inflation-correction results replicate with our trained EDL scorer (not NLI) |
| 3 | Naive overconfidence vs corrected, measured on a real-dependency subset (no synthetic perturbation) |
| 4 | Intervention accuracy + calibration reported against an audited/proxy-labeled subset |
| 5 | `related-works-positioning.md` with novelty boundary + top-3 rebuttals |
| 6 | Token-reduction ratio with conflict-retention and post-compression accuracy preserved |
