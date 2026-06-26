"""Phase-2 / 03 - Real (non-synthetic) dependency cases.

No synthetic perturbation. We take the unperturbed AVeriTeC graphs that already
contain NATURAL dependency -- repeated `source_id` and near-duplicate answers --
and the AVeriTeC `Conflicting Evidence/Cherrypicking` claims, and compare naive
vs a realistic (oracle-free) provenance-corrected verifier. Dependency comes only
from observable signals (same source/document + semantic near-duplicate), never
from oracle perturbation labels.
"""
from __future__ import annotations

import json
from typing import Dict, List

import numpy as np

from . import edl
from .fusion import fuse_record
from .oracle_dependency import UnionFind
from .projector import emb
from .schema import StressRecord, read_jsonl, stress_from_dict
from .utils import GRAPHS, RESULTS, TABLES, get_logger

LOG = get_logger("p2_03_real")
TAU_DUP = 0.90  # cosine >= this -> treat as near-duplicate (realistic, observable)


def realistic_provider(rec: StressRecord, tau: float = TAU_DUP) -> Dict:
    """Oracle-free dependency: merge nodes sharing (source_id, document_id) or with
    semantic cosine >= tau. Community stance left to the fusion (evidence-based)."""
    g = rec.graph
    nodes = g.evidence_nodes
    ids = [n.node_id for n in nodes]
    n = len(ids)
    idx = {nid: i for i, nid in enumerate(ids)}
    D = np.eye(n)
    uf = UnionFind(ids)
    # same source+document
    by_doc = {}
    for nd in nodes:
        if nd.source_id:
            by_doc.setdefault((nd.source_id, nd.document_id), []).append(nd.node_id)
    for grp in by_doc.values():
        for a in grp[1:]:
            uf.union(grp[0], a)
            D[idx[grp[0]], idx[a]] = D[idx[a], idx[grp[0]]] = 0.6
    # semantic near-duplicate
    embs = [emb(nd.content) for nd in nodes]
    for i in range(n):
        for j in range(i + 1, n):
            c = float(np.dot(embs[i], embs[j]) /
                      (np.linalg.norm(embs[i]) * np.linalg.norm(embs[j]) + 1e-9))
            if c >= tau:
                uf.union(ids[i], ids[j])
                D[i, j] = D[j, i] = max(D[i, j], c)
    comms = [[ids[k] for k in [idx[x] for x in grp]] for grp in uf.groups()]
    return {"ids": ids, "D": D, "dtype": {}, "communities": comms,
            "conflict_flag": False, "n_communities": len(comms)}


def _has_repeated_source(rec: StressRecord) -> bool:
    s = [n.source_id for n in rec.graph.evidence_nodes]
    return len(s) != len(set(s))


def evaluate(split: str = "test", mode: str = "nli") -> Dict:
    recs = [stress_from_dict(d) for d in read_jsonl(str(GRAPHS / f"stress_graphs.{split}.jsonl"))
            if d["perturbation_family"] == "clean_single"]
    recs = [r for r in recs if r.graph.metadata.get("source_dataset") == "averitec"]
    dep_subset = [r for r in recs if _has_repeated_source(r) and len(r.graph.evidence_nodes) >= 2]
    conflict_subset = [r for r in recs if r.graph.target.gold_label == "conflict"]

    def rows(subset):
        out = []
        for r in subset:
            nai = fuse_record(r, mode, "naive")
            cor = fuse_record(r, mode, "conflict_aware", dep_provider=realistic_provider)
            gi = edl.state_index(r.graph.target.gold_label)
            out.append({"gold": gi, "p_nai": nai["p"], "p_cor": cor["p"],
                        "n_nodes": nai["n_nodes"], "n_comm": cor["n_communities"],
                        "maxp_nai": float(max(nai["p"])), "maxp_cor": float(max(cor["p"]))})
        return out

    def calib(rws, key):
        P = np.stack([r[key] for r in rws]); y = np.array([r["gold"] for r in rws])
        return {"ece": edl.ece(P, y), "brier": edl.brier_score(P, y),
                "nll": edl.nll(P, y), "acc": edl.accuracy(P, y)}

    ds = rows(dep_subset)
    res = {
        "n_total_averitec": len(recs),
        "real_dependency_subset": {
            "n": len(dep_subset),
            "mean_nodes": float(np.mean([r["n_nodes"] for r in ds])),
            "mean_independent_communities_corrected": float(np.mean([r["n_comm"] for r in ds])),
            "mean_redundancy_collapsed": float(np.mean([r["n_nodes"] - r["n_comm"] for r in ds])),
            "naive": calib(ds, "p_nai"), "corrected": calib(ds, "p_cor"),
            "naive_overconfidence_maxp": float(np.mean([r["maxp_nai"] for r in ds])),
            "corrected_overconfidence_maxp": float(np.mean([r["maxp_cor"] for r in ds])),
        },
    }
    if conflict_subset:
        cs = rows(conflict_subset)
        # conflict preservation: corrected keeps refute+conflict mass off pure support
        def keepc(rws, key):
            return float(np.mean([(r[key][1] + r[key][3]) >= r[key][0] for r in rws]))
        res["conflicting_cherrypicking_subset"] = {
            "n": len(conflict_subset),
            "naive_conflict_kept": keepc(cs, "p_nai"),
            "corrected_conflict_kept": keepc(cs, "p_cor"),
            "naive": calib(cs, "p_nai"), "corrected": calib(cs, "p_cor"),
        }
    return res


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="nli")
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    res = evaluate(args.split, args.mode)
    (RESULTS / f"real_cases.{args.mode}.json").write_text(json.dumps(res, indent=2))
    s = res["real_dependency_subset"]
    md = [f"# Real (non-synthetic) dependency cases — AVeriTeC {args.split} ({args.mode})", "",
          f"Natural same-source-dependency subset: **{s['n']}** claims "
          f"(mean {s['mean_nodes']:.1f} evidence nodes → {s['mean_independent_communities_corrected']:.1f} "
          f"effective independent units; {s['mean_redundancy_collapsed']:.1f} redundant collapsed).", "",
          "| metric | naive | corrected |", "|---|---|---|",
          f"| ECE ↓ | {s['naive']['ece']:.3f} | {s['corrected']['ece']:.3f} |",
          f"| Brier ↓ | {s['naive']['brier']:.3f} | {s['corrected']['brier']:.3f} |",
          f"| NLL ↓ | {s['naive']['nll']:.3f} | {s['corrected']['nll']:.3f} |",
          f"| mean max-prob (overconfidence) ↓ | {s['naive_overconfidence_maxp']:.3f} | {s['corrected_overconfidence_maxp']:.3f} |"]
    if "conflicting_cherrypicking_subset" in res:
        c = res["conflicting_cherrypicking_subset"]
        md += ["", f"AVeriTeC Conflicting/Cherrypicking claims (**{c['n']}**, real conflict): "
               f"conflict kept (refute+conflict ≥ support) — naive **{c['naive_conflict_kept']:.3f}** "
               f"vs corrected **{c['corrected_conflict_kept']:.3f}**."]
    (TABLES / f"real_cases.{args.mode}.md").write_text("\n".join(md))
    LOG.info("\n%s", "\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
