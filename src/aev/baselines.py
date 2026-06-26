"""Component 07 - Baselines.

Every system maps a stress record to a fused Dirichlet `alpha` (or, for the
softmax baseline, a predictive distribution), so they are scored identically by
the evaluation.  Feature-access is deliberately asymmetric and reported:

  naive_edl        : sum of evidence (no correction)            -- inflation reference
  softmax          : mean of per-node softmax(evidence)         -- no Dirichlet mass
  source_dedup     : drop repeats by (source_id, document_id)   -- misses paraphrase/memory
  semantic_dedup   : merge nodes with cosine>=tau               -- erases independent corroboration
  provenance_only  : communities from EXPLICIT graph provenance -- misses untagged paraphrase
  semantic_only_dep: D_ij = cosine, dep-weighted fusion         -- confuses similarity with dependence
  oracle_corrected : conflict-aware fusion w/ oracle dependency -- our method / upper bound
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from . import STATE_INDEX
from .edl import dirichlet_stats, dissonance
from .fusion import (GAMMA_CONFLICT, SS_ALPHA, TIGHT_D, _community_stance,
                     _pool_community, fuse)
from .oracle_dependency import UnionFind
from .projector import emb
from .schema import StressRecord

SEMANTIC_TAU = 0.86
S_I, R_I, I_I, C_I = (STATE_INDEX["support"], STATE_INDEX["refute"],
                      STATE_INDEX["insufficient"], STATE_INDEX["conflict"])


def _local(rec: StressRecord, mode: str) -> np.ndarray:
    from .local_edl import local_evidence
    g = rec.graph
    return np.stack([local_evidence(n, g.target, mode) for n in g.evidence_nodes]) \
        if g.evidence_nodes else np.zeros((0, 4))


def _stats(alpha: np.ndarray) -> Dict:
    st = dirichlet_stats(alpha)
    return {"alpha": alpha, "S": float(st["S"]), "p": st["p"],
            "vacuity": float(st["vacuity"]), "dissonance": float(dissonance(alpha))}


def _cos(a: str, b: str) -> float:
    va, vb = emb(a), emb(b)
    return float(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-9))


# ---- systems -----------------------------------------------------------------

def naive_edl(rec, mode):
    e = _local(rec, mode)
    alpha = 1.0 + (e.sum(axis=0) if len(e) else np.zeros(4))
    return _stats(alpha)


def softmax_verifier(rec, mode):
    """Aggregate probabilities, not evidence mass: mean of per-node softmax."""
    e = _local(rec, mode)
    if len(e) == 0:
        p = np.ones(4) / 4
    else:
        z = e - e.max(axis=1, keepdims=True)
        pn = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
        p = pn.mean(axis=0)
    out = {"alpha": None, "S": float("nan"), "p": p, "vacuity": float("nan"), "dissonance": float("nan")}
    return out


def source_dedup(rec, mode):
    g = rec.graph
    e = _local(rec, mode)
    seen, keep = set(), []
    for i, n in enumerate(g.evidence_nodes):
        key = (n.source_id, n.document_id)
        if key in seen:
            continue
        seen.add(key)
        keep.append(i)
    alpha = 1.0 + (e[keep].sum(axis=0) if keep else np.zeros(4))
    return _stats(alpha)


def _greedy_clusters(nodes, sim_fn, tau) -> List[List[int]]:
    ids = [n.node_id for n in nodes]
    uf = UnionFind(ids)
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            if sim_fn(nodes[i].content, nodes[j].content) >= tau:
                uf.union(ids[i], ids[j])
    groups = uf.groups()
    idx = {nid: k for k, nid in enumerate(ids)}
    return [[idx[x] for x in grp] for grp in groups]


def semantic_dedup(rec, mode, tau=SEMANTIC_TAU):
    g = rec.graph
    e = _local(rec, mode)
    if len(e) == 0:
        return _stats(np.ones(4))
    clusters = _greedy_clusters(g.evidence_nodes, _cos, tau)
    E = np.zeros(4)
    for cl in clusters:
        E += e[cl].max(axis=0)  # per-state max within semantic cluster
    return _stats(1.0 + E)


def provenance_only(rec, mode):
    """Communities from EXPLICIT in-graph provenance edges + exact same
    (source_id, document_id).  No semantics, no hidden oracle."""
    g = rec.graph
    e = _local(rec, mode)
    if len(e) == 0:
        return _stats(np.ones(4))
    ids = [n.node_id for n in g.evidence_nodes]
    idx = {nid: i for i, nid in enumerate(ids)}
    uf = UnionFind(ids)
    for pe in g.provenance_edges:
        if pe.source in idx and pe.target in idx:
            uf.union(pe.source, pe.target)
    # exact same source+document -> same community
    by_doc = {}
    for n in g.evidence_nodes:
        if n.source_id and n.document_id:
            by_doc.setdefault((n.source_id, n.document_id), []).append(n.node_id)
    for grp in by_doc.values():
        for a in grp[1:]:
            uf.union(grp[0], a)
    # build a D over these communities for pooling decisions (tight vs same-source)
    n = len(ids)
    D = np.eye(n)
    for pe in g.provenance_edges:
        if pe.source in idx and pe.target in idx:
            from .stress import D_OF
            d = D_OF.get(pe.edge_type, 0.6)
            D[idx[pe.source], idx[pe.target]] = d
            D[idx[pe.target], idx[pe.source]] = d
    for grp in by_doc.values():
        for a in grp[1:]:
            D[idx[grp[0]], idx[a]] = 1.0
            D[idx[a], idx[grp[0]]] = 1.0
    comms = [[idx[x] for x in grp] for grp in uf.groups()]
    E = np.sum([_pool_community(e, m, D) for m in comms], axis=0)
    return _stats(1.0 + E)


def semantic_only_dep(rec, mode, lam=1.0):
    """D_ij = cosine similarity; soft dependency-weighted fusion.  Over-discounts
    independent corroboration (similar but independent) and rare refute."""
    g = rec.graph
    e = _local(rec, mode)
    n = len(e)
    if n == 0:
        return _stats(np.ones(4))
    D = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            c = max(0.0, _cos(g.evidence_nodes[i].content, g.evidence_nodes[j].content))
            D[i, j] = D[j, i] = c
    Doff = D.copy(); np.fill_diagonal(Doff, 0.0)
    w = np.exp(-lam * Doff.max(axis=1)) if n > 1 else np.array([1.0])
    return _stats(1.0 + (w[:, None] * e).sum(axis=0))


def oracle_corrected(rec, mode):
    from .fusion import fuse_record
    out = fuse_record(rec, mode, "conflict_aware")
    return {"alpha": out["alpha"], "S": out["S"], "p": out["p"],
            "vacuity": out["vacuity"], "dissonance": out["dissonance"]}


SYSTEMS = {
    "naive_edl": naive_edl,
    "softmax": softmax_verifier,
    "source_dedup": source_dedup,
    "semantic_dedup": semantic_dedup,
    "provenance_only": provenance_only,
    "semantic_only_dep": semantic_only_dep,
    "oracle_corrected": oracle_corrected,
}
