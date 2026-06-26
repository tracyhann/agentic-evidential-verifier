"""Component 06 - Provenance-corrected evidential fusion (the core method).

All variants map per-node non-negative evidence vectors e_i (over support,
refute, insufficient, conflict) to a fused Dirichlet alpha = 1 + E:

  naive            : E = sum_i e_i                         (inflates under duplicates)
  oracle_community : E = sum_C pool(e_i in C)              (copy-invariant correction)
  dep_weighted     : E = sum_i w_i e_i, w_i=exp(-lambda*max_j D_ij)   (soft, for learned D)
  conflict_aware   : oracle_community + independent-conflict mass      (full method)

Community pooling: per-state MAX for *tight* communities (internal dependency
D>=TIGHT_D=0.85: exact dup / derived / memory / intermediate) gives exact
copy-invariance; capped sum for same-source communities (D~0.6; chunks may add
limited complementary detail). Note the MAX guarantee is gated on the dependency
*value*, not type: under a learned estimator a true duplicate whose predicted D
falls below 0.85 would be capped-summed instead (in practice D MAE is ~0.015 so
duplicates score ~1.0). Conflict mass is added only when distinct support- and
refute-dominant communities coexist (stance read from pooled evidence).
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from . import STATE_INDEX
from .edl import dirichlet_stats, dissonance

LAMBDA = 1.0       # dep_weighted novelty decay
SS_ALPHA = 0.30    # same-source complementary-detail factor
TIGHT_D = 0.85
GAMMA_CONFLICT = 1.0  # independent-conflict mass scale

S_I, R_I = STATE_INDEX["support"], STATE_INDEX["refute"]
I_I, C_I = STATE_INDEX["insufficient"], STATE_INDEX["conflict"]


def _max_internal_D(D: np.ndarray, members: List[int]) -> float:
    if len(members) < 2:
        return 0.0
    m = 0.0
    for a in range(len(members)):
        for b in range(a + 1, len(members)):
            m = max(m, D[members[a], members[b]])
    return m


def _pool_community(evid: np.ndarray, members: List[int], D: np.ndarray) -> np.ndarray:
    if len(members) == 1:
        return evid[members[0]].copy()
    sub = evid[members]                      # (m,4)
    mx = sub.max(axis=0)
    maxD = _max_internal_D(D, members)
    if maxD >= TIGHT_D:                       # exact dup / derived / memory / intermediate
        return mx
    # same-source family: max + capped complementary detail
    return mx + SS_ALPHA * (sub.sum(axis=0) - mx)


def _community_stance(stances: List[str], members: List[int]) -> str:
    s = [stances[m] for m in members]
    if all(x == "refutes" for x in s):
        return "refute"
    if all(x == "supports" for x in s):
        return "support"
    if any(x == "supports" for x in s) and any(x == "refutes" for x in s):
        return "mixed"
    return "support" if any(x == "supports" for x in s) else (
        "refute" if any(x == "refutes" for x in s) else "other")


def _evidence_stance(ec: np.ndarray, margin: float = 1.2) -> str:
    """Community stance inferred from the POOLED EVIDENCE itself (not gold
    stance labels). In Mode B this evidence comes from the NLI local scorer, so
    conflict detection is driven by observed evidence, not the answer key."""
    s, r = ec[S_I], ec[R_I]
    if s > margin * max(r, 1e-9) and s > 1e-3:
        return "support"
    if r > margin * max(s, 1e-9) and r > 1e-3:
        return "refute"
    return "other"


def fuse(evid: np.ndarray, ids: List[str], D: np.ndarray,
         communities: List[List[str]], stances: List[str],
         conflict_flag: bool, variant: str,
         lam: float = LAMBDA, gamma: float = GAMMA_CONFLICT) -> np.ndarray:
    """Return fused alpha (4,)."""
    n = len(ids)
    idx = {nid: i for i, nid in enumerate(ids)}

    if variant == "naive":
        E = evid.sum(axis=0)
        return 1.0 + E

    if variant == "dep_weighted":
        if n == 1:
            w = np.array([1.0])
        else:
            Doff = D.copy()
            np.fill_diagonal(Doff, 0.0)
            w = np.exp(-lam * Doff.max(axis=1))
        E = (w[:, None] * evid).sum(axis=0)
        return 1.0 + E

    # community-based (oracle_community / conflict_aware)
    comm_members = [[idx[x] for x in comm] for comm in communities]
    comm_evid = [_pool_community(evid, m, D) for m in comm_members]
    E = np.sum(comm_evid, axis=0) if comm_evid else np.zeros(4)
    alpha = 1.0 + E

    if variant == "oracle_community":
        return alpha

    if variant == "conflict_aware":
        # Self-consistent conflict rule: add conflict mass only when there are
        # >=1 support-dominant AND >=1 refute-dominant DISTINCT communities, with
        # stance inferred from each community's POOLED EVIDENCE (not gold labels,
        # not an external flag). A dependent/mixed community (support~refute) is
        # classified "other" and contributes to neither pool, so it can never by
        # itself trigger conflict.
        sup_comms = [ec for ec in comm_evid if _evidence_stance(ec) == "support"]
        ref_comms = [ec for ec in comm_evid if _evidence_stance(ec) == "refute"]
        if sup_comms and ref_comms:
            sup_mass = sum(float(ec[S_I]) for ec in sup_comms)
            ref_mass = sum(float(ec[R_I]) for ec in ref_comms)
            alpha[C_I] += gamma * min(sup_mass, ref_mass)
        return alpha

    raise ValueError(variant)


# ---- record-level driver -----------------------------------------------------

def fuse_record(rec, mode: str, variant: str, dep_provider=None) -> Dict:
    """Compute fused alpha + diagnostics for one stress record.

    mode: local-evidence mode ('gold'|'nli').
    variant: fusion variant.
    dep_provider: callable(rec)->dep_info dict; defaults to oracle_dependency.build.
    """
    from . import oracle_dependency
    from .local_edl import local_evidence

    g = rec.graph
    nodes = g.evidence_nodes
    ids = [n.node_id for n in nodes]
    if not ids:
        # empty graph -> pure vacuity
        alpha = np.ones(4)
        st = dirichlet_stats(alpha)
        return {"alpha": alpha, "S": float(st["S"]), "p": st["p"], "vacuity": float(st["vacuity"]),
                "dissonance": float(dissonance(alpha)), "n_communities": 0, "n_nodes": 0}

    evid = np.stack([local_evidence(n, g.target, mode) for n in nodes])
    stances = [g.stance_of(nid) for nid in ids]

    dep = (dep_provider or oracle_dependency.build)(rec)
    D = dep["D"]
    communities = dep["communities"]
    conflict_flag = dep["conflict_flag"]

    alpha = fuse(evid, ids, D, communities, stances, conflict_flag, variant)
    st = dirichlet_stats(alpha)
    # independent-conflict signal: distinct EVIDENCE-support and EVIDENCE-refute
    # communities coexist (same rule the conflict-aware mass uses; not the local
    # NLI conflict dimension).
    idx = {nid: i for i, nid in enumerate(ids)}
    n_sup = n_ref = 0
    for comm in communities:
        ec = _pool_community(evid, [idx[x] for x in comm], D)
        es = _evidence_stance(ec)
        n_sup += (es == "support")
        n_ref += (es == "refute")
    return {
        "alpha": alpha, "S": float(st["S"]), "p": st["p"],
        "vacuity": float(st["vacuity"]), "dissonance": float(dissonance(alpha)),
        "n_communities": len(communities), "n_nodes": len(ids),
        "conflict_flag": bool(conflict_flag),
        "independent_conflict": bool(n_sup >= 1 and n_ref >= 1),
        "n_support_comm": int(n_sup), "n_refute_comm": int(n_ref),
    }
