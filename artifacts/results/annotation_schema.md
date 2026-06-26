# Audit annotation schema

Annotate each row (one verification target + its evidence):

- **human_action** — the single best online action, one of:
  `continue` | `retrieve_independent` | `block_memory` | `report_conflict` | `accept`
- **human_dependency_note** — free text: are any evidence items duplicates,
  paraphrases, same-source chunks, memory restatements, or genuinely independent?
  Flag if a lone item disagrees with the rest (independent conflict).

`proxy_gold_action` is the construction-time label (traces only); ignore it while
annotating, then compare. Replace the harness's proxy labels with `human_action`
to recompute intervention accuracy on human labels.
