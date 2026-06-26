# 01 — Long-horizon traces: prefix graphs + online intervention

## Purpose

Lift the verifier from a static target-centered graph to a **running agent
trace**. Evidence inflation is fundamentally a long-horizon phenomenon: the same
fact is retrieved, chunked, summarized into memory, reused as an intermediate
claim, and cited in the final answer. We test whether provenance-corrected fusion
(a) detects inflation *during* execution at each prefix, and (b) chooses the right
online intervention, where naive EDL would keep gaining false confidence.

## Trace generation (no hosted LLM needed)

For each AVeriTeC base graph, deterministically grow a step sequence
`T = [s_1 ... s_N]` (N up to ~24) over an evidence "story":

| Step kind | Produces node | Provenance |
| --------- | ------------- | ---------- |
| `retrieve` | RetrievedEvidence (real AVeriTeC QA answer) | new source |
| `chunk` | same-source chunk | `same_source` of the retrieved doc |
| `summarize` | MemorySummary | `memory_reuse` of a prior node |
| `intermediate` | IntermediateClaim | `intermediate_claim_reuse` |
| `tool_call` / `tool_reuse` | ToolResult (re)used | `tool_result_reuse` |
| `cite` | GeneratedAnswerSpan citing memory | `derived_summary` |
| `independent` | independent corroboration / refutation | independent |

Two trace *regimes* per base graph, matched on the same underlying facts:
- **inflating regime**: the agent keeps re-deriving the same source (dup/summary/
  memory/intermediate/tool-reuse) — apparent support grows, real independence does not.
- **healthy regime**: the agent retrieves genuinely independent sources.

A subset injects an **independent refutation** late in the trace (conflict regime).

## Prefix graphs

For each trace emit cumulative prefixes `G_5, G_10, G_15, ..., G_N`. At each
prefix run naive vs corrected fusion and record S, p, vacuity, conflict, effective
independent community count.

## Per-prefix outputs (online certificate)

| Output | Definition |
| ------ | ---------- |
| evidence sufficiency | enough *independent* evidence so far? (corrected S over independent communities ≥ τ_suff) |
| dependency inflation | naive_S − corrected_S at this prefix (inflation gap) |
| conflict | independent support & refute communities coexist |
| recommended action | `continue` / `retrieve_independent` / `block_memory` / `validate_tool` / `report_conflict` / `accept` |

## Intervention policy (rule-over-certificate, v1)

```
if conflict:                      report_conflict
elif independent_community_count < k_min and inflation_gap large:
                                  retrieve_independent
elif last step was memory/intermediate derived & adds no independent mass:
                                  block_memory   (or validate_tool for tool reuse)
elif corrected independent support sufficient:
                                  accept
else:                             continue
```

Gold action per prefix is known by construction (we know which steps were
derivative vs independent), enabling intervention metrics.

## Metrics

| Metric | Desired |
| ------ | ------- |
| Inflation-detection AUROC at prefix | high (corrected gap separates inflating vs healthy regime) |
| Time-to-correct-action | corrected fires `retrieve_independent`/`block_memory` earlier than naive ever does |
| Online intervention accuracy / unnecessary-intervention rate | high / low |
| Accept-precision | accuracy among accepted prefixes |
| Naive false-accept rate | naive accepts inflating traces; corrected does not |
| Effective-independent-count error vs prefix length | low for corrected |

## Acceptance

| Check | Pass |
| ----- | ---- |
| Inflation regime separable at prefix level | corrected inflation-gap AUROC ≫ 0.5 |
| Earlier correct action | corrected median time-to-`retrieve_independent` < naive (which never triggers) |
| Conflict at prefix | late independent refute flips corrected to `report_conflict`, naive stays `accept` |
