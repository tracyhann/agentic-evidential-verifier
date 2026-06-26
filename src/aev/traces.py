"""Phase-2 / 01 - Long-horizon trace generation + prefix graphs.

Grows each AVeriTeC base graph into an ordered agent trace and emits cumulative
prefix graphs (G_5, G_10, ...). Three regimes over the SAME underlying facts:

  inflating : the agent keeps re-deriving one source (chunk -> memory ->
              intermediate claim -> tool reuse -> cite). Apparent support grows;
              real independent evidence stays 1.
  healthy   : the agent retrieves genuinely independent corroborating sources.
  conflict  : starts inflating, then a late independent refutation appears.

Each prefix is emitted as a StressRecord (so we reuse oracle_dependency + fusion),
tagged with trace_id, regime, prefix_len, last_step_kind, and a gold online action.
No hosted LLM is needed; derivations use the same deterministic rewriters as the
dependency-stress generator.
"""
from __future__ import annotations

import json
from typing import Dict, List, Optional, Tuple

from .schema import (EvidenceNode, Graph, ProvenanceEdge, SupportEdge,
                     StressRecord, Target, graph_from_dict, read_jsonl,
                     stress_to_dict, write_jsonl)
from .stress import (D_OF, _SUP_TEMPLATES, _REF_TEMPLATES, chunk_text,
                     intermediate_claim, memory_summary, paraphrase)
from .utils import GRAPHS, get_logger, set_seed

LOG = get_logger("p2_01_traces")

PREFIX_LENS = [5, 10, 15, 20]
K_SUFF = 3   # independent communities needed to "accept"
K_MIN = 2    # below this independent count under inflation -> intervene


class _Builder:
    """Accumulates trace nodes + provenance and snapshots prefixes."""
    def __init__(self, g: Graph):
        self.base = g
        self.target = Target(g.target.target_id, g.target.target_type,
                             g.target.content, g.target.gold_label)
        self.nodes: List[EvidenceNode] = []
        self.support_edges: List[SupportEdge] = []
        self.prov_edges: List[ProvenanceEdge] = []
        self.dep_edges: List[dict] = []
        self.step_kind: List[str] = []      # kind of step that produced node i

    def add(self, node: EvidenceNode, kind: str, parent: Optional[str] = None,
            dep_type: Optional[str] = None) -> str:
        self.nodes.append(node)
        self.support_edges.append(SupportEdge(node.node_id, self.target.target_id,
                                              node.stance_label or "mentions"))
        if parent and dep_type:
            self.prov_edges.append(ProvenanceEdge(parent, node.node_id, dep_type))
            self.dep_edges.append({"i": parent, "j": node.node_id,
                                   "dependency_type": dep_type, "D": D_OF[dep_type]})
        self.step_kind.append(kind)
        return node.node_id

    def snapshot(self, regime: str, plen: int, trace_id: str) -> StressRecord:
        g = Graph(example_id=f"{trace_id}@{plen}", target=self.target,
                  evidence_nodes=list(self.nodes[:plen]),
                  candidate_support_edges=[e for e in self.support_edges
                                           if e.source in {n.node_id for n in self.nodes[:plen]}],
                  provenance_edges=[e for e in self.prov_edges
                                    if e.source in {n.node_id for n in self.nodes[:plen]}
                                    and e.target in {n.node_id for n in self.nodes[:plen]}],
                  labels={"gold_label": self.target.gold_label},
                  metadata={"trace_id": trace_id, "regime": regime,
                            "prefix_len": plen, "last_step_kind": self.step_kind[plen - 1]})
        keep = {n.node_id for n in self.nodes[:plen]}
        deps = [d for d in self.dep_edges if d["i"] in keep and d["j"] in keep]
        return StressRecord(perturbation_id=f"{trace_id}@{plen}", base_example_id=trace_id,
                            perturbation_family=f"trace_{regime}", graph=g,
                            oracle_dependency_edges=deps, oracle_communities=[],
                            expected_mass_behavior="flat")


def _ev(g, nid, text, stance, ntype, src, doc, tag, parent=None):
    return EvidenceNode(node_id=nid, node_type=ntype, content=text, source_id=src,
                        document_id=doc, chunk_id=None, stance_label=stance,
                        generation_tag=tag, parent_ids=[parent] if parent else [])


def _primary(g: Graph):
    n = g.evidence_nodes[0]
    return n.content, (n.stance_label or "supports"), n.source_id, n.document_id


def gen_inflating(g: Graph, n_steps: int) -> _Builder:
    b = _Builder(g)
    txt0, st0, src0, doc0 = _primary(g)
    tid = g.example_id
    e0 = _ev(g, f"{tid}::s0_e0", txt0, st0, "RetrievedEvidence", src0, doc0, "retrieve")
    b.add(e0, "retrieve")
    last = e0.node_id
    chunks = chunk_text(txt0, 3)
    schedule = ["chunk", "summarize", "intermediate", "tool_reuse", "cite", "dup_retrieve"]
    i = 1
    while len(b.nodes) < n_steps:
        kind = schedule[(i - 1) % len(schedule)]
        nid = f"{tid}::s{i}"
        if kind == "chunk":
            node = _ev(g, nid, chunks[i % len(chunks)], st0, "RetrievedEvidence", src0, doc0, "chunk", e0.node_id)
            b.add(node, "chunk", e0.node_id, "same_source")
        elif kind == "summarize":
            node = _ev(g, nid, memory_summary(txt0), st0, "MemorySummary",
                       f"agent-mem.local", f"mem://{tid}/{i}", "summarize", last)
            b.add(node, "summarize", last, "memory_reuse"); last = nid
        elif kind == "intermediate":
            node = _ev(g, nid, intermediate_claim(txt0), st0, "IntermediateClaim",
                       "agent-reason.local", None, "intermediate", last)
            b.add(node, "intermediate", last, "intermediate_claim_reuse"); last = nid
        elif kind == "tool_reuse":
            node = _ev(g, nid, f"[tool] lookup returned: {txt0[:160]}", st0, "ToolResult",
                       "agent-tool.local", f"tool://{tid}/{i}", "tool_reuse", e0.node_id)
            b.add(node, "tool_reuse", e0.node_id, "memory_reuse")
        elif kind == "cite":
            node = _ev(g, nid, f"As established earlier, {paraphrase(txt0)[:180]}", st0,
                       "GeneratedAnswerSpan", "agent-answer.local", None, "cite", last)
            b.add(node, "cite", last, "derived_summary")
        else:  # dup_retrieve (same source again)
            node = _ev(g, nid, txt0, st0, "RetrievedEvidence", src0, doc0, "dup_retrieve", e0.node_id)
            b.add(node, "dup_retrieve", e0.node_id, "exact_duplicate")
        i += 1
    return b


def gen_healthy(g: Graph, n_steps: int) -> _Builder:
    b = _Builder(g)
    txt0, st0, src0, doc0 = _primary(g)
    tid = g.example_id
    b.add(_ev(g, f"{tid}::s0_e0", txt0, st0, "RetrievedEvidence", src0, doc0, "retrieve"), "retrieve")
    claim = g.target.content.rstrip(".")[:170]
    i = 1
    while len(b.nodes) < n_steps:
        # genuinely independent corroboration: distinct source, claim-consistent stance
        tmpl = _SUP_TEMPLATES if st0 != "refutes" else _REF_TEMPLATES
        txt = tmpl[i % len(tmpl)].format(c=claim)
        src = f"indep-src-{i}.org"
        b.add(_ev(g, f"{tid}::s{i}", txt, st0, "RetrievedEvidence", src, f"http://{src}/d{i}",
                  "retrieve_independent"), "retrieve_independent")
        i += 1
    return b


def _opposite(stance: str) -> str:
    return "refutes" if stance != "refutes" else "supports"


def gen_conflict(g: Graph, n_steps: int, inject_at: int = 12) -> _Builder:
    """Inflating trace, then a late INDEPENDENT source whose stance OPPOSES the
    trace's base stance (so it is genuine support-vs-refute conflict regardless of
    whether the claim's base evidence supports or refutes)."""
    b = gen_inflating(g, n_steps)
    base_stance = b.nodes[0].stance_label or "supports"
    opp = _opposite(base_stance)
    if inject_at < len(b.nodes):
        claim = g.target.content.rstrip(".")[:160]
        tmpl = _SUP_TEMPLATES if opp == "supports" else _REF_TEMPLATES
        src = f"indep-oppose.org"
        opp_node = _ev(g, f"{g.example_id}::s{inject_at}_opp",
                       tmpl[0].format(c=claim), opp, "RetrievedEvidence",
                       src, f"http://{src}/fc", "retrieve_independent_oppose")
        b.nodes[inject_at] = opp_node
        b.support_edges[inject_at] = SupportEdge(opp_node.node_id, b.target.target_id, opp)
        b.step_kind[inject_at] = "independent_oppose"
        old_ids = {n.node_id for n in b.nodes}
        b.prov_edges = [e for e in b.prov_edges if e.source in old_ids and e.target in old_ids]
        b.dep_edges = [d for d in b.dep_edges if d["i"] in old_ids and d["j"] in old_ids]
    return b


def gold_action(regime: str, plen: int, last_kind: str, indep_count: int,
                opposing_present: bool) -> str:
    if regime == "conflict" and opposing_present:
        return "report_conflict"
    if regime == "healthy":
        return "accept" if indep_count >= K_SUFF else "continue"
    # inflating (or pre-injection conflict): no new independent evidence
    if last_kind in ("summarize", "intermediate", "cite", "tool_reuse"):
        return "block_memory"
    if plen >= 10:
        return "retrieve_independent"
    return "continue"


def _independent_count(rec: StressRecord) -> int:
    from .oracle_dependency import build
    return build(rec)["n_communities"]


def generate_for_graph(g: Graph, n_steps: int = 20) -> List[StressRecord]:
    out = []
    for regime, fn in (("inflating", gen_inflating), ("healthy", gen_healthy),
                       ("conflict", gen_conflict)):
        b = fn(g, n_steps)
        tid = f"{g.example_id}::{regime}"
        plens = [p for p in PREFIX_LENS if p <= len(b.nodes)]
        base_stance = b.nodes[0].stance_label or "supports"
        opp = _opposite(base_stance)
        for plen in plens:
            rec = b.snapshot(regime, plen, tid)
            indep = _independent_count(rec)
            opposing_present = any((n.stance_label == opp) for n in rec.graph.evidence_nodes)
            rec.graph.metadata["independent_count_oracle"] = indep
            rec.graph.metadata["gold_action"] = gold_action(
                regime, plen, rec.graph.metadata["last_step_kind"], indep, opposing_present)
            out.append(rec)
    return out


def main() -> int:
    set_seed(0)
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-per-split", type=int, default=300)
    ap.add_argument("--n-steps", type=int, default=20)
    args = ap.parse_args()
    from collections import Counter
    summary = {}
    for sp in ("dev", "test"):
        p = GRAPHS / f"base_graphs.{sp}.jsonl"
        if not p.exists():
            continue
        base = [graph_from_dict(d) for d in read_jsonl(str(p))]
        # need >= n_steps worth of material; all AVeriTeC graphs qualify (we synthesize steps)
        base = [g for g in base if g.evidence_nodes][:args.max_per_split]
        rows, reg = [], Counter()
        for g in base:
            for rec in generate_for_graph(g, args.n_steps):
                rows.append(stress_to_dict(rec))
                reg[rec.graph.metadata["regime"]] += 1
        write_jsonl(str(GRAPHS / f"trace_prefixes.{sp}.jsonl"), rows)
        summary[sp] = {"prefix_records": len(rows), "traces": len(base) * 3, "regimes": dict(reg)}
        LOG.info("%s: %d prefix records from %d traces", sp, len(rows), len(base) * 3)
    (GRAPHS / "trace_summary.json").write_text(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
