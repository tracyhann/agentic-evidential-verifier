# 06 — Context-compression benefit ("compress redundancy, not disagreement")

## Purpose

Practical payoff: the provenance communities that drive the correction also let us
compress a long trace into one canonical node per independent community + provenance
pointers, dropping duplicate/derivative artifacts — WHILE keeping rare independent
disagreement. Reuses the communities already computed; near-zero extra modeling.

## Method

Given a trace/graph and its communities (oracle or learned):
- keep one **canonical representative** per community (highest local evidence),
- keep ALL independent communities (never merge across stance),
- drop duplicate/derivative members, replace with a community summary + pointer,
- always keep independent refute/conflict communities verbatim.

Compressed context = canonical reps + community summaries + pointers + conflicts.

## Metrics

| Metric | Definition | Desired |
| ------ | ---------- | ------- |
| Token-reduction ratio | tokens(compressed)/tokens(full) | < 1 (lower better) |
| Evidence retention | independent support/refute communities kept | 1.0 |
| Conflict retention under compression | rare independent refute survives | 1.0 |
| Verification agreement after compression | verdict(compressed) == verdict(full) | high |

## Acceptance

Substantial token reduction on inflating traces with conflict-retention = 1.0 and
unchanged corrected verdict — demonstrating "compress redundancy, not disagreement."
