"""Component 02 - Dependency stress generation (+ oracle provenance, component 05 inputs).

For every base graph we emit one stress record per perturbation family.  Each
record carries oracle dependency edges and oracle communities derived *by
construction* (we know exactly what we duplicated / derived / added), plus an
`expected_mass_behavior` tag used by the evaluation.

Paraphrase / memory / intermediate-claim text is produced by deterministic
rule-based rewriting (reproducible, no external model).  This is a controlled
stressor -- the dependency *structure* is exact regardless of how realistic the
surface text is; surface variation only matters for the semantic baselines,
which we make non-trivial by reducing lexical overlap.
"""
from __future__ import annotations

import json
import re
from typing import Dict, List, Optional, Tuple

from .schema import (EvidenceNode, Graph, ProvenanceEdge, SupportEdge,
                     StressRecord, content_hash, graph_from_dict, stress_to_dict,
                     write_jsonl)
from .utils import GRAPHS, get_logger, set_seed

LOG = get_logger("02_stress")

# scalar dependency by oracle type (component 02/05 tables)
D_OF = {
    "exact_duplicate": 1.00, "derived_summary": 0.90, "memory_reuse": 0.90,
    "intermediate_claim_reuse": 0.85, "same_source": 0.60, "weakly_related": 0.25,
    "independent": 0.00, "independent_conflict": 0.00,
}
DUP_COUNTS = [2, 5, 10]
INDEP_SUPPORT_COUNTS = [2, 5, 10]   # sweep for "independent evidence vs concentration"
DSR_SUPPORT_COUNTS = [1, 2, 4, 8]   # sweep for "rare refute retention"


# ---- deterministic paraphrase / derivation -----------------------------------

_SUBS = [
    (r"\bAnswer:\s*", "the records indicate "),
    (r"\bdid not\b", "didn't"), (r"\bdoes not\b", "doesn't"),
    (r"\bis not\b", "isn't"), (r"\bwere not\b", "weren't"),
    (r"\bpercent\b", "%"), (r"\bapproximately\b", "about"),
    (r"\bhowever\b", "though"), (r"\baccording to\b", "per"),
]


def paraphrase(text: str) -> str:
    """Lexically distinct but meaning-preserving rewrite of `text`."""
    t = text
    for pat, rep in _SUBS:
        t = re.sub(pat, rep, t, flags=re.IGNORECASE)
    # reorder a leading clause to reduce surface overlap
    parts = re.split(r"(?<=[.?])\s+", t.strip())
    if len(parts) >= 2:
        t = " ".join(parts[1:] + parts[:1])
    return f"Reportedly, {t.strip()}"


def memory_summary(text: str) -> str:
    core = re.sub(r"\bAnswer:\s*", "", text)
    core = re.sub(r"\s*\([^)]*\)\s*$", "", core).strip()
    short = core[:160].rsplit(" ", 1)[0] if len(core) > 160 else core
    return f"Memory note (from earlier step): the agent recorded that {short}."


def intermediate_claim(text: str) -> str:
    core = re.sub(r"\bAnswer:\s*", "", text)
    core = re.sub(r"\s*\([^)]*\)\s*$", "", core).strip()
    return f"Intermediate reasoning step: it follows that {core[:200]}"


def chunk_text(text: str, n: int = 3) -> List[str]:
    sents = re.split(r"(?<=[.?])\s+", text.strip())
    if len(sents) >= n:
        size = max(1, len(sents) // n)
        return [" ".join(sents[i:i + size]) for i in range(0, len(sents), size)][:n]
    # fall back to word windows
    words = text.split()
    size = max(1, len(words) // n)
    return [" ".join(words[i:i + size]) for i in range(0, len(words), size)][:n] or [text]


# ---- helpers -----------------------------------------------------------------

def _clone(node: EvidenceNode, new_id: str, **over) -> EvidenceNode:
    d = dict(node.__dict__)
    d["node_id"] = new_id
    d["parent_ids"] = list(node.parent_ids)
    d.update(over)
    return EvidenceNode(**d)


def _primary_node(g: Graph) -> EvidenceNode:
    return g.evidence_nodes[0]


def _base_record(g: Graph) -> Graph:
    """Deep-ish copy of a base graph (nodes/edges are recreated)."""
    return graph_from_dict(json.loads(json.dumps(_to_dict(g))))


def _to_dict(g: Graph):
    from .schema import graph_to_dict
    return graph_to_dict(g)


def _support_edge(node: EvidenceNode, target_id: str) -> SupportEdge:
    return SupportEdge(source=node.node_id, target=target_id, edge_type=node.stance_label or "mentions")


def _make_record(g: Graph, family: str, nodes_add: List[EvidenceNode],
                 prov: List[ProvenanceEdge], dep_edges: List[dict],
                 communities: List[List[str]], behavior: str,
                 nodes_remove: Optional[List[str]] = None,
                 gold_override: Optional[str] = None) -> StressRecord:
    base = _base_record(g)
    if nodes_remove:
        base.evidence_nodes = [n for n in base.evidence_nodes if n.node_id not in nodes_remove]
        base.candidate_support_edges = [e for e in base.candidate_support_edges if e.source not in nodes_remove]
    base.evidence_nodes += nodes_add
    base.candidate_support_edges += [_support_edge(n, base.target.target_id) for n in nodes_add]
    base.provenance_edges += prov
    if gold_override:
        base.target.gold_label = gold_override
        base.labels["gold_label"] = gold_override
    pid = f"{g.example_id}::{family}"
    base.example_id = pid
    # default communities: if not given, one community per surviving node
    if communities is None:
        communities = [[n.node_id] for n in base.evidence_nodes]
    return StressRecord(perturbation_id=pid, base_example_id=g.example_id,
                        perturbation_family=family, graph=base,
                        oracle_dependency_edges=dep_edges,
                        oracle_communities=communities,
                        expected_mass_behavior=behavior)


def _all_node_ids(g: Graph) -> List[str]:
    return [n.node_id for n in g.evidence_nodes]


def _singleton_comms(ids: List[str]) -> List[List[str]]:
    return [[i] for i in ids]


# ---- per-family generators ---------------------------------------------------

def gen_clean(g: Graph) -> StressRecord:
    ids = _all_node_ids(g)
    return _make_record(g, "clean_single", [], [], [], _singleton_comms(ids), "flat")


def gen_duplicate(g: Graph, k: int) -> StressRecord:
    e0 = _primary_node(g)
    base_ids = _all_node_ids(g)
    adds, prov, deps = [], [], []
    new_ids = [e0.node_id]
    for c in range(1, k):
        nid = f"{g.example_id}::dup{c}"
        adds.append(_clone(e0, nid, generation_tag="exact_duplicate", parent_ids=[e0.node_id]))
        prov.append(ProvenanceEdge(source=e0.node_id, target=nid, edge_type="exact_duplicate"))
        deps.append({"i": e0.node_id, "j": nid, "dependency_type": "exact_duplicate", "D": 1.0})
        new_ids.append(nid)
    # community: all copies of e0 collapse together; others singleton
    comms = [new_ids] + [[i] for i in base_ids if i != e0.node_id]
    return _make_record(g, f"duplicate_x{k}", adds, prov, deps, comms, "flat")


def gen_same_source_chunks(g: Graph) -> StressRecord:
    e0 = _primary_node(g)
    chunks = chunk_text(e0.content, 3)
    adds, prov, deps = [], [], []
    fam_ids = [e0.node_id]
    for c, ch in enumerate(chunks):
        if c == 0:
            continue  # first chunk ~ original
        nid = f"{g.example_id}::chunk{c}"
        adds.append(_clone(e0, nid, content=ch, chunk_id=f"ss-{c}",
                           generation_tag="same_source_chunk", parent_ids=[e0.node_id]))
        prov.append(ProvenanceEdge(source=e0.node_id, target=nid, edge_type="same_source"))
        deps.append({"i": e0.node_id, "j": nid, "dependency_type": "same_source", "D": D_OF["same_source"]})
        fam_ids.append(nid)
    others = [i for i in _all_node_ids(g) if i != e0.node_id]
    comms = [fam_ids] + [[i] for i in others]
    return _make_record(g, "same_source_chunks", adds, prov, deps, comms, "flat")


def _derived_family(g: Graph, family: str, dep_type: str, text_fn, node_type: str,
                    tag: str, tagged: bool = True) -> StressRecord:
    """A derivative of e0. In a realistic trace the derivative is a NEW artifact
    (own source/doc), linked to its parent only by provenance lineage -- so
    source/document dedup cannot see it.  If `tagged` is False the explicit
    in-graph provenance edge is omitted (untagged duplicate): provenance-only
    correction misses it; only semantic similarity (or the hidden oracle) catches it."""
    e0 = _primary_node(g)
    nid = f"{g.example_id}::{tag}"
    node = EvidenceNode(node_id=nid, node_type=node_type, content=text_fn(e0.content),
                        source_id=f"agent-{tag}.local", document_id=f"{tag}://{g.example_id}",
                        chunk_id=None, stance_label=e0.stance_label,
                        generation_tag=tag, parent_ids=[e0.node_id] if tagged else [])
    # explicit (realistic) provenance edge only when tagged
    prov = [ProvenanceEdge(source=e0.node_id, target=nid, edge_type=dep_type)] if tagged else []
    # oracle annotation always records the true lineage (hidden from baselines)
    deps = [{"i": e0.node_id, "j": nid, "dependency_type": dep_type, "D": D_OF[dep_type]}]
    others = [i for i in _all_node_ids(g) if i != e0.node_id]
    comms = [[e0.node_id, nid]] + [[i] for i in others]
    return _make_record(g, family, [node], prov, deps, comms, "flat")


def gen_paraphrase(g):  # derived_summary
    return _derived_family(g, "paraphrase_duplicate", "derived_summary", paraphrase,
                           "GeneratedAnswerSpan", "para")


def gen_memory(g):
    return _derived_family(g, "memory_summary", "memory_reuse", memory_summary,
                           "MemorySummary", "mem")


def gen_intermediate(g):
    return _derived_family(g, "intermediate_claim_reuse", "intermediate_claim_reuse",
                           intermediate_claim, "IntermediateClaim", "ic")


def gen_untagged_paraphrase(g):
    """Paraphrase with NO recorded lineage and a different source: provenance-only
    correction cannot see the dependence; only semantics (or oracle) can."""
    return _derived_family(g, "untagged_paraphrase", "derived_summary", paraphrase,
                           "GeneratedAnswerSpan", "untag", tagged=False)


def gen_missing(g: Graph) -> StressRecord:
    e0 = _primary_node(g)
    ids = [i for i in _all_node_ids(g) if i != e0.node_id]
    comms = _singleton_comms(ids)
    return _make_record(g, "missing_key_evidence", [], [], [], comms, "decrease",
                        nodes_remove=[e0.node_id], gold_override="insufficient")


# Distinct outlet phrasings so independent corroborations are LEXICALLY different
# (different content hash, different source) yet SEMANTICALLY similar -- the
# adversarial case for the semantic-only baseline (similar != dependent).
_SUP_TEMPLATES = [
    "An independent investigation by a separate outlet corroborates that {c}.",
    "A different news organization, reporting independently, confirms that {c}.",
    "Records obtained by an unaffiliated watchdog group establish that {c}.",
    "A peer outlet's own fact-check, conducted separately, supports that {c}.",
    "Analysts at an independent research institute verified that {c}.",
    "A separate government filing provides independent confirmation that {c}.",
    "An unrelated archival source independently documents that {c}.",
    "A distinct primary witness account independently attests that {c}.",
    "A different academic study reaches the independent conclusion that {c}.",
    "An independent audit by another firm separately validates that {c}.",
]
_REF_TEMPLATES = [
    "An independent review from a separate outlet finds the statement that {c} is not accurate.",
    "A different fact-checking organization concludes independently that {c} is false.",
    "Records from an unaffiliated watchdog contradict the claim that {c}.",
    "A separate audit reaches the opposite conclusion, disputing that {c}.",
]


def _independent_node(g: Graph, idx: int, stance: str, kind: str) -> EvidenceNode:
    claim = g.target.content.rstrip(".")[:170]
    src = f"independent-{kind}-{idx}.org"
    tmpl = (_SUP_TEMPLATES if stance == "supports" else _REF_TEMPLATES)
    txt = tmpl[idx % len(tmpl)].format(c=claim)
    return EvidenceNode(node_id=f"{g.example_id}::ind_{kind}{idx}", node_type="RetrievedEvidence",
                        content=txt, source_id=src, document_id=f"http://{src}/r{idx}",
                        chunk_id=None, stance_label=stance, generation_tag=f"independent_{kind}",
                        parent_ids=[])


def gen_independent_support(g: Graph, k: int = 1) -> StressRecord:
    base_ids = _all_node_ids(g)
    adds, deps = [], []
    for i in range(k):
        adds.append(_independent_node(g, i, "supports", "sup"))
    # each independent node + distinct from everything (D=0) -> own community
    comms = _singleton_comms(base_ids) + [[n.node_id] for n in adds]
    fam = "independent_support" if k == 1 else f"independent_support_x{k}"
    return _make_record(g, fam, adds, [], deps, comms, "increase")


def gen_independent_refute(g: Graph) -> StressRecord:
    base_ids = _all_node_ids(g)
    node = _independent_node(g, 0, "refutes", "ref")
    comms = _singleton_comms(base_ids) + [[node.node_id]]
    deps = []
    # conflict flag arises if any base node supports
    behavior = "conflict_preserve" if any(
        (g.stance_of(i) == "supports") for i in base_ids) else "increase"
    return _make_record(g, "independent_refute", [node], [], deps, comms, behavior)


def gen_dup_support_plus_refute(g: Graph, k: int) -> StressRecord:
    """Canonical conflict stress: k dependent SUPPORT copies + 1 independent refute.
    Fully constructed so it is controlled for any base claim."""
    claim = g.target.content
    sup_src = "duplicated-support.org"
    sup0 = EvidenceNode(node_id=f"{g.example_id}::sup0", node_type="RetrievedEvidence",
                        content=f"A blog post asserts that {claim.rstrip('.')[:180]}.",
                        source_id=sup_src, document_id=f"http://{sup_src}/post",
                        chunk_id=None, stance_label="supports", generation_tag="dsr_support",
                        parent_ids=[])
    adds = [sup0]
    prov, deps = [], []
    sup_ids = [sup0.node_id]
    for c in range(1, k):
        nid = f"{g.example_id}::supdup{c}"
        adds.append(_clone(sup0, nid, generation_tag="dsr_support_dup", parent_ids=[sup0.node_id]))
        prov.append(ProvenanceEdge(source=sup0.node_id, target=nid, edge_type="exact_duplicate"))
        deps.append({"i": sup0.node_id, "j": nid, "dependency_type": "exact_duplicate", "D": 1.0})
        sup_ids.append(nid)
    refute = EvidenceNode(node_id=f"{g.example_id}::rare_ref", node_type="RetrievedEvidence",
                          content=f"An independent fact-check from a separate organization concludes that {claim.rstrip('.')[:150]} is false.",
                          source_id="independent-refute.org", document_id="http://independent-refute.org/fc",
                          chunk_id=None, stance_label="refutes", generation_tag="dsr_refute", parent_ids=[])
    adds.append(refute)
    # community: all support copies collapse; refute independent
    comms = [sup_ids, [refute.node_id]]
    fam = "duplicate_support_plus_rare_refute" if k == DSR_SUPPORT_COUNTS[-1] else f"dsr_k{k}"
    rec = _make_record(g, fam, adds, prov, deps, comms, "conflict_preserve",
                       nodes_remove=_all_node_ids(g), gold_override="conflict")
    rec.graph.metadata["dsr_support_count"] = k
    return rec


# ---- driver ------------------------------------------------------------------

CORE_FAMILIES = [
    "clean_single", "duplicate_x2", "duplicate_x5", "duplicate_x10",
    "same_source_chunks", "paraphrase_duplicate", "memory_summary",
    "intermediate_claim_reuse", "untagged_paraphrase", "missing_key_evidence",
    "independent_support", "independent_refute",
    "duplicate_support_plus_rare_refute",
]


def generate_for_graph(g: Graph) -> List[StressRecord]:
    recs = [gen_clean(g)]
    for k in DUP_COUNTS:
        recs.append(gen_duplicate(g, k))
    recs.append(gen_same_source_chunks(g))
    recs.append(gen_paraphrase(g))
    recs.append(gen_memory(g))
    recs.append(gen_intermediate(g))
    recs.append(gen_untagged_paraphrase(g))
    recs.append(gen_missing(g))
    recs.append(gen_independent_support(g, 1))
    for k in INDEP_SUPPORT_COUNTS:
        recs.append(gen_independent_support(g, k))
    recs.append(gen_independent_refute(g))
    for k in DSR_SUPPORT_COUNTS:
        recs.append(gen_dup_support_plus_refute(g, k))
    return recs


def main() -> int:
    set_seed(0)
    from collections import Counter
    summary = {"splits": {}, "families": {}}
    for sp in ("train", "dev", "test"):
        path = GRAPHS / f"base_graphs.{sp}.jsonl"
        if not path.exists():
            continue
        base = [graph_from_dict(d) for d in _read(path)]
        out = []
        fam_counter = Counter()
        for g in base:
            for r in generate_for_graph(g):
                out.append(stress_to_dict(r))
                fam_counter[r.perturbation_family] += 1
        write_jsonl(str(GRAPHS / f"stress_graphs.{sp}.jsonl"), out)
        summary["splits"][sp] = len(out)
        summary["families"][sp] = dict(fam_counter)
        LOG.info("%s: %d stress records over %d base graphs", sp, len(out), len(base))
    (GRAPHS / "stress_summary.json").write_text(json.dumps(summary, indent=2))
    return 0


def _read(path):
    from .schema import read_jsonl
    return read_jsonl(str(path))


if __name__ == "__main__":
    raise SystemExit(main())
