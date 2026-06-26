"""Component 05 - Oracle dependency.

Deterministic upper-bound dependency signal built from perturbation provenance
(NOT learned semantics).  Produces:
  * symmetric pairwise dependency matrix D (with type labels),
  * evidence communities (union-find over dependent pairs + exact-content dup),
  * conflict flag (independent support community AND independent refute community).

This isolates the central question: *if dependency is known, does corrected
fusion fix evidence-mass inflation?*
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from .schema import Graph, StressRecord, content_hash


class UnionFind:
    def __init__(self, items: List[str]):
        self.parent = {x: x for x in items}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra

    def groups(self) -> List[List[str]]:
        out: Dict[str, List[str]] = {}
        for x in self.parent:
            out.setdefault(self.find(x), []).append(x)
        return list(out.values())


# dependency types that fuse nodes into one community
MERGE_TYPES = {"exact_duplicate", "derived_summary", "memory_reuse",
               "intermediate_claim_reuse", "same_source"}


def build(rec: StressRecord) -> Dict:
    """Return oracle dependency structure for a stress record."""
    g = rec.graph
    ids = [n.node_id for n in g.evidence_nodes]
    idx = {nid: i for i, nid in enumerate(ids)}
    n = len(ids)
    D = np.zeros((n, n), dtype=float)
    np.fill_diagonal(D, 1.0)
    dtype = {}  # (i,j)->type

    uf = UnionFind(ids)

    # 1) oracle dependency edges from generation provenance
    for e in rec.oracle_dependency_edges:
        i, j, t, d = e["i"], e["j"], e["dependency_type"], float(e["D"])
        if i in idx and j in idx:
            D[idx[i], idx[j]] = max(D[idx[i], idx[j]], d)
            D[idx[j], idx[i]] = D[idx[i], idx[j]]
            dtype[(idx[i], idx[j])] = t
            dtype[(idx[j], idx[i])] = t
            if t in MERGE_TYPES:
                uf.union(i, j)

    # 2) exact-content duplicates not already linked (same content hash)
    by_hash: Dict[str, List[str]] = {}
    for nd in g.evidence_nodes:
        by_hash.setdefault(content_hash(nd.content), []).append(nd.node_id)
    for grp in by_hash.values():
        for a in grp[1:]:
            D[idx[grp[0]], idx[a]] = 1.0
            D[idx[a], idx[grp[0]]] = 1.0
            dtype.setdefault((idx[grp[0]], idx[a]), "exact_duplicate")
            uf.union(grp[0], a)

    communities = uf.groups()

    # 3) conflict flag: at least one community with support stance AND one with refute,
    #    where the two communities are independent (different source families)
    def comm_stance(comm: List[str]) -> str:
        stances = [g.stance_of(c) for c in comm]
        if any(s == "refutes" for s in stances) and not all(s == "refutes" for s in stances):
            return "mixed"
        if all(s == "refutes" for s in stances):
            return "refute"
        if any(s == "supports" for s in stances):
            return "support"
        return "other"

    has_support = any(comm_stance(c) == "support" for c in communities)
    has_refute = any(comm_stance(c) in ("refute", "mixed") and
                     any(g.stance_of(x) == "refutes" for x in c) for c in communities)
    conflict_flag = bool(has_support and has_refute)

    return {"ids": ids, "D": D, "dtype": dtype, "communities": communities,
            "conflict_flag": conflict_flag,
            "n_communities": len(communities)}


def oracle_pair_labels(rec: StressRecord) -> List[Tuple[str, str, str, float, int, int]]:
    """For the learned-dependency estimator's supervision: every ordered-unique
    node pair -> (type, D, same_community, opposite_stance_independent)."""
    g = rec.graph
    info = build(rec)
    ids = info["ids"]
    idx = {nid: i for i, nid in enumerate(ids)}
    comm_of = {}
    for ci, comm in enumerate(info["communities"]):
        for x in comm:
            comm_of[x] = ci
    D = info["D"]
    dtype = info["dtype"]
    out = []
    for a in range(len(ids)):
        for b in range(a + 1, len(ids)):
            ia, ib = ids[a], ids[b]
            t = dtype.get((a, b))
            d = D[a, b]
            same_comm = int(comm_of[ia] == comm_of[ib])
            sa, sb = g.stance_of(ia), g.stance_of(ib)
            opp_ind = int((sa, sb) in {("supports", "refutes"), ("refutes", "supports")} and d < 0.25)
            if t is None:
                t = "independent_conflict" if opp_ind else ("independent" if d < 0.25 else "weakly_related")
            out.append((ia, ib, t, float(d), same_comm, opp_ind))
    return out
