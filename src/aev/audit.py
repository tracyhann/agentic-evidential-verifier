"""Phase-2 / 04 - Audit subset + intervention & calibration harness.

Three deliverables:
  (1) a stratified audit subset rendered for human annotation (CSV + schema);
  (2) per-action intervention precision/recall on the long-horizon traces
      (proxy gold = the construction-time gold action; swap in human labels by
      replacing the labels column);
  (3) selective prediction (risk-coverage / AURC) under dependency stress:
      does corrected vacuity rank its errors better than naive's, so a verifier
      that abstains on the most-uncertain cases keeps lower error?

The metrics run now on proxy labels; dropping a human-labelled file in is a
column swap.
"""
from __future__ import annotations

import json
from typing import Dict, List

import numpy as np
import pandas as pd

from .schema import read_jsonl, stress_from_dict
from .utils import GRAPHS, RESULTS, TABLES, get_logger

LOG = get_logger("p2_04_audit")
ACTIONS = ["continue", "retrieve_independent", "block_memory", "report_conflict", "accept"]


# ---- selective prediction (risk-coverage / AURC) ----------------------------

def aurc(uncertainty: np.ndarray, error: np.ndarray) -> float:
    """Area under risk-coverage curve: sort ascending by uncertainty, sweep
    coverage, average cumulative error. Lower is better."""
    order = np.argsort(uncertainty)
    err = np.asarray(error)[order]
    risks = np.cumsum(err) / (np.arange(len(err)) + 1)
    return float(risks.mean())


def selective_risk(mode: str, split: str = "test") -> Dict:
    df = pd.read_parquet(RESULTS / f"predictions.{mode}.{split}.parquet")
    from .evaluation import DEP_STRESS
    sub = df[df.family.isin(["clean_single"] + DEP_STRESS)]
    out = {}
    for s in ["naive_edl", "oracle_corrected"]:
        d = sub[sub.system == s]
        if d.vacuity.isna().all():
            continue
        err = (d.pred_idx.to_numpy() != d.gold_idx.to_numpy()).astype(int)
        out[s] = {"aurc": aurc(d.vacuity.to_numpy(), err),
                  "error_rate": float(err.mean()),
                  # does higher vacuity correlate with error? (Spearman)
                  "vacuity_error_spearman": float(pd.Series(d.vacuity.to_numpy())
                                                  .corr(pd.Series(err), method="spearman"))}
    return out


# ---- intervention precision / recall on traces ------------------------------

def intervention_report(mode: str, split: str = "test") -> Dict:
    p = RESULTS / f"longhorizon.{mode}.{split}.parquet"
    if not p.exists():
        return {}
    df = pd.read_parquet(p)
    from sklearn.metrics import classification_report
    rep = classification_report(df.gold_action, df.act_corr, labels=ACTIONS,
                                output_dict=True, zero_division=0)
    rep_naive = classification_report(df.gold_action, df.act_naive, labels=ACTIONS,
                                      output_dict=True, zero_division=0)
    return {"corrected": {a: {"precision": round(rep[a]["precision"], 3),
                              "recall": round(rep[a]["recall"], 3),
                              "f1": round(rep[a]["f1-score"], 3), "support": int(rep[a]["support"])}
                          for a in ACTIONS if a in rep},
            "corrected_macro_f1": round(rep["macro avg"]["f1-score"], 3),
            "naive_macro_f1": round(rep_naive["macro avg"]["f1-score"], 3)}


# ---- audit subset for human annotation --------------------------------------

def make_audit_subset(n: int = 600, split: str = "test") -> int:
    rng = np.random.RandomState(0)
    rows = []
    # stratified over trace prefixes (action labels)
    tr = [stress_from_dict(d) for d in read_jsonl(str(GRAPHS / f"trace_prefixes.{split}.jsonl"))]
    rng.shuffle(tr)
    per = max(1, n // 2 // 4)
    seen = {}
    for r in tr:
        ga = r.graph.metadata.get("gold_action")
        if seen.get(ga, 0) >= per:
            continue
        seen[ga] = seen.get(ga, 0) + 1
        g = r.graph
        rows.append({"id": r.perturbation_id, "kind": "trace_prefix",
                     "regime": g.metadata.get("regime"), "prefix_len": g.metadata.get("prefix_len"),
                     "claim": g.target.content[:300],
                     "evidence": " || ".join(n.content[:120] for n in g.evidence_nodes[:8]),
                     "proxy_gold_action": ga, "human_action": "", "human_dependency_note": ""})
        if len(rows) >= n // 2:
            break
    # stratified over stress families (verdict labels)
    st = [stress_from_dict(d) for d in read_jsonl(str(GRAPHS / f"stress_graphs.{split}.jsonl"))]
    rng.shuffle(st)
    fseen = {}
    for r in st:
        f = r.perturbation_family
        if fseen.get(f, 0) >= max(1, n // 2 // 18):
            continue
        fseen[f] = fseen.get(f, 0) + 1
        g = r.graph
        rows.append({"id": r.perturbation_id, "kind": "stress",
                     "regime": f, "prefix_len": "",
                     "claim": g.target.content[:300],
                     "evidence": " || ".join(n.content[:120] for n in g.evidence_nodes[:8]),
                     "proxy_gold_action": "", "human_action": "", "human_dependency_note": ""})
        if len(rows) >= n:
            break
    pd.DataFrame(rows).to_csv(RESULTS / "audit_subset.csv", index=False)
    schema = """# Audit annotation schema

Annotate each row (one verification target + its evidence):

- **human_action** — the single best online action, one of:
  `continue` | `retrieve_independent` | `block_memory` | `report_conflict` | `accept`
- **human_dependency_note** — free text: are any evidence items duplicates,
  paraphrases, same-source chunks, memory restatements, or genuinely independent?
  Flag if a lone item disagrees with the rest (independent conflict).

`proxy_gold_action` is the construction-time label (traces only); ignore it while
annotating, then compare. Replace the harness's proxy labels with `human_action`
to recompute intervention accuracy on human labels.
"""
    (RESULTS / "annotation_schema.md").write_text(schema)
    LOG.info("wrote audit_subset.csv (%d rows) + annotation_schema.md", len(rows))
    return len(rows)


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="nli"); ap.add_argument("--split", default="test")
    args = ap.parse_args()
    res = {"selective_risk": selective_risk(args.mode, args.split),
           "intervention": intervention_report(args.mode, args.split)}
    n = make_audit_subset(600, args.split)
    res["audit_subset_rows"] = n
    (RESULTS / f"audit.{args.mode}.json").write_text(json.dumps(res, indent=2))
    sr = res["selective_risk"]; iv = res["intervention"]
    md = [f"# Audit + calibration harness ({args.mode}, {args.split})", "",
          "## Selective prediction under dependency stress (AURC ↓, vacuity-ranked)"]
    for s, v in sr.items():
        md.append(f"- {s}: AURC **{v['aurc']:.3f}**, error-rate {v['error_rate']:.3f}, "
                  f"vacuity↔error ρ={v['vacuity_error_spearman']:.3f}")
    if iv:
        md += ["", "## Online intervention (proxy gold action, traces)",
               f"- macro-F1: corrected **{iv['corrected_macro_f1']}** vs naive {iv['naive_macro_f1']}", "",
               "| action | precision | recall | f1 | support |", "|---|---|---|---|---|"]
        for a, m in iv["corrected"].items():
            md.append(f"| {a} | {m['precision']} | {m['recall']} | {m['f1']} | {m['support']} |")
    md += ["", f"Audit subset for human annotation: `artifacts/results/audit_subset.csv` ({n} rows) "
           f"+ `annotation_schema.md` (proxy labels now; human labels are a column swap)."]
    (TABLES / f"audit.{args.mode}.md").write_text("\n".join(md))
    LOG.info("\n%s", "\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
