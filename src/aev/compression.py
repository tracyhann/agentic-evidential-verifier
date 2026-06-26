"""Phase-2 / 06 - Context compression: "compress redundancy, not disagreement".

The provenance communities that drive the correction also compress a trace: keep
one canonical representative per independent community (always keeping independent
conflict communities), drop duplicate/derivative members. We measure token
reduction, conflict retention, and whether the corrected verdict is preserved --
versus a naive truncation baseline that keeps the first-K artifacts (and loses
late independent conflict).
"""
from __future__ import annotations

import json
from typing import Dict, List

import numpy as np

from .fusion import fuse_record
from .oracle_dependency import build as oracle_build
from .schema import Graph, StressRecord, read_jsonl, stress_from_dict
from .utils import GRAPHS, RESULTS, TABLES, get_logger

LOG = get_logger("p2_06_compress")


def _tokens(nodes) -> int:
    return sum(len(n.content.split()) for n in nodes)


def _verdict(rec: StressRecord, mode: str, variant="conflict_aware") -> int:
    return int(np.asarray(fuse_record(rec, mode, variant)["p"]).argmax())


def community_compress(rec: StressRecord, mode: str) -> StressRecord:
    """Keep the highest-local-evidence representative of each community."""
    from .local_edl import local_evidence
    g = rec.graph
    info = oracle_build(rec)
    by_id = {n.node_id: n for n in g.evidence_nodes}
    keep = []
    for comm in info["communities"]:
        best = max(comm, key=lambda nid: local_evidence(by_id[nid], g.target, mode).max())
        keep.append(best)
    kept = [by_id[k] for k in keep]
    cg = Graph(example_id=g.example_id + "::comp", target=g.target, evidence_nodes=kept,
               candidate_support_edges=[e for e in g.candidate_support_edges if e.source in keep],
               provenance_edges=[], labels=g.labels, metadata=g.metadata)
    return StressRecord(rec.perturbation_id + "::comp", rec.base_example_id,
                        rec.perturbation_family, cg, [], [], rec.expected_mass_behavior)


def truncate(rec: StressRecord, k: int) -> StressRecord:
    g = rec.graph
    kept = g.evidence_nodes[:k]
    ids = {n.node_id for n in kept}
    cg = Graph(g.example_id + "::trunc", g.target, kept,
               [e for e in g.candidate_support_edges if e.source in ids], [], g.labels, g.metadata)
    return StressRecord(rec.perturbation_id + "::trunc", rec.base_example_id,
                        rec.perturbation_family, cg, [], [], rec.expected_mass_behavior)


def evaluate(split="test", mode="nli") -> Dict:
    recs = [stress_from_dict(d) for d in read_jsonl(str(GRAPHS / f"trace_prefixes.{split}.jsonl"))]
    recs = [r for r in recs if r.graph.metadata.get("prefix_len") == 20]
    rows = []
    for r in recs:
        full_v = _verdict(r, mode)
        full_t = _tokens(r.graph.evidence_nodes)
        comp = community_compress(r, mode)
        comp_v = _verdict(comp, mode)
        comp_t = _tokens(comp.graph.evidence_nodes)
        full_conf = fuse_record(r, mode, "conflict_aware")["independent_conflict"]
        comp_conf = fuse_record(comp, mode, "conflict_aware")["independent_conflict"]
        # truncation baseline keeps same node budget as our compression
        tr = truncate(r, len(comp.graph.evidence_nodes))
        tr_conf = fuse_record(tr, mode, "conflict_aware")["independent_conflict"]
        rows.append({"regime": r.graph.metadata["regime"],
                     "tok_full": full_t, "tok_comp": comp_t,
                     "verdict_keep": int(comp_v == full_v),
                     "full_conf": int(full_conf), "comp_conf": int(comp_conf), "tr_conf": int(tr_conf),
                     "n_full": len(r.graph.evidence_nodes), "n_comp": len(comp.graph.evidence_nodes)})
    import pandas as pd
    df = pd.DataFrame(rows)
    res = {"n": len(df),
           "token_reduction_ratio": float(1 - df.tok_comp.sum() / df.tok_full.sum()),
           "mean_nodes_full": float(df.n_full.mean()), "mean_nodes_comp": float(df.n_comp.mean()),
           "verdict_preserved": float(df.verdict_keep.mean())}
    conf = df[df.full_conf == 1]
    res["conflict_cases"] = int(len(conf))
    res["conflict_retention_community_compress"] = float(conf.comp_conf.mean()) if len(conf) else float("nan")
    res["conflict_retention_truncation_baseline"] = float(conf.tr_conf.mean()) if len(conf) else float("nan")
    res["token_reduction_by_regime"] = (df.groupby("regime")
                                        .apply(lambda g: 1 - g.tok_comp.sum() / g.tok_full.sum(),
                                               include_groups=False).round(3).to_dict())
    return res


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="nli"); ap.add_argument("--split", default="test")
    args = ap.parse_args()
    res = evaluate(args.split, args.mode)
    (RESULTS / f"compression.{args.mode}.json").write_text(json.dumps(res, indent=2))
    md = [f"# Context compression — trace prefixes len=20 ({args.mode}, {args.split})", "",
          f"- token reduction: **{res['token_reduction_ratio']*100:.1f}%** "
          f"(mean {res['mean_nodes_full']:.1f} → {res['mean_nodes_comp']:.1f} nodes)",
          f"- corrected verdict preserved after compression: **{res['verdict_preserved']:.3f}**",
          f"- conflict retention (our community-compress): **{res['conflict_retention_community_compress']:.3f}** "
          f"vs truncation baseline {res['conflict_retention_truncation_baseline']:.3f} "
          f"(on {res['conflict_cases']} conflict traces)",
          f"- token reduction by regime: {res['token_reduction_by_regime']}"]
    (TABLES / f"compression.{args.mode}.md").write_text("\n".join(md))
    LOG.info("\n%s", "\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
