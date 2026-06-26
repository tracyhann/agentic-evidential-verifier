"""Canonical target-centered evidence-graph schema (component 01).

A graph is a single verification *target* (a claim/answer span) plus the
candidate *evidence nodes*, evidence-to-target *support edges*, and
node-to-node *provenance edges*. Stress records (component 02) extend a base
graph with a perturbation family and oracle dependency/community annotations.

Design rules enforced here:
  * `target_id` is unique inside a graph.
  * Model-forbidden fields (source_dataset, split, perturbation_family,
    generation_tag) live in `metadata`/top-level and are NEVER part of the
    feature path -- the projector reads only `content` + safe provenance flags.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

# ---- controlled vocabularies -------------------------------------------------

TARGET_TYPES = ("Claim", "AnswerSpan")
NODE_TYPES = (
    "RetrievedEvidence", "QAAnswer", "GeneratedAnswerSpan",
    "MemorySummary", "IntermediateClaim",
)
STANCE_LABELS = ("supports", "refutes", "insufficient_for", "mentions", "conflicting")
SUPPORT_EDGE_TYPES = ("supports", "refutes", "insufficient_for", "mentions", "conflicting")
PROVENANCE_EDGE_TYPES = (
    "exact_duplicate", "derived_summary", "memory_reuse",
    "intermediate_claim_reuse", "same_source", "weakly_related",
)
# Oracle dependency vocabulary (component 05).
DEPENDENCY_TYPES = (
    "exact_duplicate", "derived_summary", "memory_reuse",
    "intermediate_claim_reuse", "same_source", "weakly_related",
    "independent", "independent_conflict",
)
GOLD_LABELS = ("support", "refute", "insufficient", "conflict")


def content_hash(text: str) -> str:
    return hashlib.sha1(text.strip().lower().encode("utf-8")).hexdigest()[:16]


@dataclass
class Target:
    target_id: str
    target_type: str
    content: str
    gold_label: str  # one of GOLD_LABELS


@dataclass
class EvidenceNode:
    node_id: str
    node_type: str
    content: str
    source_id: Optional[str] = None      # source family (e.g. domain)
    document_id: Optional[str] = None    # finer than source (e.g. full url)
    chunk_id: Optional[str] = None
    stance_label: Optional[str] = None   # training/eval; GOLD-derived here, so it is
    #                                      excluded from the realistic learned model's features
    generation_tag: Optional[str] = None  # synthetic-only provenance (FORBIDDEN as model input)
    parent_ids: List[str] = field(default_factory=list)  # derived_from lineage

    def chash(self) -> str:
        return content_hash(self.content)


@dataclass
class SupportEdge:
    source: str   # node_id
    target: str   # target_id
    edge_type: str  # SUPPORT_EDGE_TYPES


@dataclass
class ProvenanceEdge:
    source: str   # node_id (parent)
    target: str   # node_id (child / derivative)
    edge_type: str  # PROVENANCE_EDGE_TYPES


@dataclass
class Graph:
    example_id: str
    target: Target
    evidence_nodes: List[EvidenceNode] = field(default_factory=list)
    candidate_support_edges: List[SupportEdge] = field(default_factory=list)
    provenance_edges: List[ProvenanceEdge] = field(default_factory=list)
    labels: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    # ---- convenience ----
    def node(self, node_id: str) -> EvidenceNode:
        for n in self.evidence_nodes:
            if n.node_id == node_id:
                return n
        raise KeyError(node_id)

    def stance_of(self, node_id: str) -> str:
        for e in self.candidate_support_edges:
            if e.source == node_id:
                return e.edge_type
        n = self.node(node_id)
        return n.stance_label or "mentions"


@dataclass
class StressRecord:
    """A perturbed graph with oracle dependency annotations (component 02/05)."""
    perturbation_id: str
    base_example_id: str
    perturbation_family: str
    graph: Graph
    # oracle annotations (available to oracle baselines + metrics; FORBIDDEN to learned models)
    oracle_dependency_edges: List[Dict[str, Any]] = field(default_factory=list)
    oracle_communities: List[List[str]] = field(default_factory=list)
    expected_mass_behavior: str = "flat"  # flat|increase|decrease|conflict_preserve


# ---- (de)serialization -------------------------------------------------------

def _asdict(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj):
        return {k: _asdict(v) for k, v in dataclasses.asdict(obj).items()}
    if isinstance(obj, list):
        return [_asdict(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _asdict(v) for k, v in obj.items()}
    return obj


def graph_to_dict(g: Graph) -> Dict[str, Any]:
    return _asdict(g)


def graph_from_dict(d: Dict[str, Any]) -> Graph:
    t = Target(**d["target"])
    nodes = [EvidenceNode(**n) for n in d.get("evidence_nodes", [])]
    sup = [SupportEdge(**e) for e in d.get("candidate_support_edges", [])]
    prov = [ProvenanceEdge(**e) for e in d.get("provenance_edges", [])]
    return Graph(
        example_id=d["example_id"], target=t, evidence_nodes=nodes,
        candidate_support_edges=sup, provenance_edges=prov,
        labels=d.get("labels", {}), metadata=d.get("metadata", {}),
    )


def stress_to_dict(s: StressRecord) -> Dict[str, Any]:
    d = _asdict(s)
    d["graph"] = graph_to_dict(s.graph)
    return d


def stress_from_dict(d: Dict[str, Any]) -> StressRecord:
    return StressRecord(
        perturbation_id=d["perturbation_id"],
        base_example_id=d["base_example_id"],
        perturbation_family=d["perturbation_family"],
        graph=graph_from_dict(d["graph"]),
        oracle_dependency_edges=d.get("oracle_dependency_edges", []),
        oracle_communities=d.get("oracle_communities", []),
        expected_mass_behavior=d.get("expected_mass_behavior", "flat"),
    )


# ---- jsonl io ----------------------------------------------------------------

def write_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    import os
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows
