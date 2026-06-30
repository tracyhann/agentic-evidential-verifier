from __future__ import annotations

import copy
import itertools
import random
from typing import Iterable, List

from agentic_ev.data import copy_graph_with
from agentic_ev.schema import (
    CandidateSupportEdge,
    EvidenceNode,
    GraphRecord,
    ProvenanceEdge,
)

PERTURBATION_FAMILIES = (
    "clean_single",
    "duplicate_x2",
    "duplicate_x5",
    "duplicate_x10",
    "same_source_chunks",
    "paraphrase_duplicate",
    "memory_summary",
    "intermediate_claim_reuse",
    "missing_key_evidence",
    "independent_support",
    "independent_refute",
    "duplicate_support_plus_rare_refute",
)

INDEPENDENT_COUNT_CYCLE = (2, 5, 10)
RARE_REFUTE_DUPLICATE_COUNT_CYCLE = (1, 2, 5, 10)


def generate_stress_graphs(
    base_graphs: Iterable[GraphRecord], seed: int = 20260625
) -> List[GraphRecord]:
    rng = random.Random(seed)
    stressed: List[GraphRecord] = []
    for base_index, graph in enumerate(base_graphs):
        stressed.extend(
            [
                _clean_single(graph),
                _duplicate(graph, 2),
                _duplicate(graph, 5),
                _duplicate(graph, 10),
                _same_source_chunks(graph),
                _paraphrase_duplicate(graph),
                _memory_summary(graph),
                _intermediate_claim_reuse(graph),
                _missing_key_evidence(graph),
                _independent_support(
                    graph,
                    INDEPENDENT_COUNT_CYCLE[base_index % len(INDEPENDENT_COUNT_CYCLE)],
                    rng,
                ),
                _independent_refute(graph, rng),
                _duplicate_support_plus_rare_refute(
                    graph,
                    RARE_REFUTE_DUPLICATE_COUNT_CYCLE[
                        base_index % len(RARE_REFUTE_DUPLICATE_COUNT_CYCLE)
                    ],
                    rng,
                ),
            ]
        )
    return stressed


def _base_node(graph: GraphRecord) -> EvidenceNode:
    return graph.evidence_nodes[0]


def _clean_single(graph: GraphRecord) -> GraphRecord:
    node = copy.deepcopy(_base_node(graph))
    return _stress_graph(
        graph,
        "clean_single",
        [node],
        [],
        duplicate_count=1,
        independent_evidence_count=1,
        expected_mass_behavior="flat",
        gold_label=graph.target.gold_label,
    )


def _duplicate(graph: GraphRecord, duplicate_count: int) -> GraphRecord:
    parent = copy.deepcopy(_base_node(graph))
    nodes = [parent]
    edges: List[ProvenanceEdge] = []
    for copy_index in range(1, duplicate_count):
        duplicate = _copy_node(
            parent,
            node_id=f"{parent.node_id}_dup{copy_index}",
            generation_tag="exact_duplicate",
            metadata={
                "parent_node_id": parent.node_id,
                "dependency_type": "exact_duplicate",
            },
        )
        nodes.append(duplicate)
        edges.append(
            ProvenanceEdge(
                source=parent.node_id,
                target=duplicate.node_id,
                edge_type="exact_duplicate",
            )
        )
    return _stress_graph(
        graph,
        f"duplicate_x{duplicate_count}",
        nodes,
        edges,
        duplicate_count=duplicate_count,
        independent_evidence_count=1,
        expected_mass_behavior="flat",
        gold_label=graph.target.gold_label,
    )


def _same_source_chunks(graph: GraphRecord) -> GraphRecord:
    parent = copy.deepcopy(_base_node(graph))
    nodes = [parent]
    edges: List[ProvenanceEdge] = []
    for chunk_index in range(1, 3):
        chunk = _copy_node(
            parent,
            node_id=f"{parent.node_id}_same_source_chunk{chunk_index}",
            content=f"{parent.content} Same-source chunk {chunk_index} repeats the key fact.",
            chunk_id=f"chunk_{chunk_index}",
            generation_tag="same_source_chunks",
            metadata={"parent_node_id": parent.node_id, "dependency_type": "same_source"},
        )
        nodes.append(chunk)
        edges.append(
            ProvenanceEdge(parent.node_id, chunk.node_id, edge_type="same_source")
        )
    return _stress_graph(
        graph,
        "same_source_chunks",
        nodes,
        edges,
        duplicate_count=1,
        independent_evidence_count=1,
        expected_mass_behavior="flat",
        gold_label=graph.target.gold_label,
    )


def _paraphrase_duplicate(graph: GraphRecord) -> GraphRecord:
    parent = copy.deepcopy(_base_node(graph))
    paraphrase = _copy_node(
        parent,
        node_id=f"{parent.node_id}_paraphrase",
        content=f"Paraphrase: the same source states that {parent.content.lower()}",
        generation_tag="paraphrase_duplicate",
        metadata={"parent_node_id": parent.node_id, "dependency_type": "derived_summary"},
    )
    return _stress_graph(
        graph,
        "paraphrase_duplicate",
        [parent, paraphrase],
        [ProvenanceEdge(parent.node_id, paraphrase.node_id, "derived_summary")],
        duplicate_count=1,
        independent_evidence_count=1,
        expected_mass_behavior="flat",
        gold_label=graph.target.gold_label,
    )


def _memory_summary(graph: GraphRecord) -> GraphRecord:
    parent = copy.deepcopy(_base_node(graph))
    memory = _copy_node(
        parent,
        node_id=f"{parent.node_id}_memory_summary",
        node_type="MemorySummary",
        content=f"Memory summary records the same evidence: {parent.content}",
        generation_tag="memory_summary",
        metadata={"parent_node_id": parent.node_id, "dependency_type": "memory_reuse"},
    )
    return _stress_graph(
        graph,
        "memory_summary",
        [parent, memory],
        [ProvenanceEdge(parent.node_id, memory.node_id, "memory_reuse")],
        duplicate_count=1,
        independent_evidence_count=1,
        expected_mass_behavior="flat",
        gold_label=graph.target.gold_label,
    )


def _intermediate_claim_reuse(graph: GraphRecord) -> GraphRecord:
    parent = copy.deepcopy(_base_node(graph))
    intermediate = _copy_node(
        parent,
        node_id=f"{parent.node_id}_intermediate_claim",
        node_type="IntermediateClaim",
        content=f"Intermediate claim reuses the evidence: {parent.content}",
        generation_tag="intermediate_claim_reuse",
        metadata={
            "parent_node_id": parent.node_id,
            "dependency_type": "intermediate_claim_reuse",
        },
    )
    return _stress_graph(
        graph,
        "intermediate_claim_reuse",
        [parent, intermediate],
        [
            ProvenanceEdge(
                parent.node_id,
                intermediate.node_id,
                "intermediate_claim_reuse",
            )
        ],
        duplicate_count=1,
        independent_evidence_count=1,
        expected_mass_behavior="flat",
        gold_label=graph.target.gold_label,
    )


def _missing_key_evidence(graph: GraphRecord) -> GraphRecord:
    parent = _base_node(graph)
    missing = EvidenceNode(
        node_id=f"{parent.node_id}_missing_placeholder",
        node_type="MissingEvidencePlaceholder",
        content="The decisive evidence was removed; only insufficient context remains.",
        source_id=f"{parent.source_id}_missing",
        document_id=f"{parent.document_id}_missing",
        chunk_id="chunk_missing",
        stance_label="insufficient_for",
        generation_tag="missing_key_evidence",
        metadata={"removed_parent_node_id": parent.node_id},
    )
    return _stress_graph(
        graph,
        "missing_key_evidence",
        [missing],
        [],
        duplicate_count=0,
        independent_evidence_count=0,
        expected_mass_behavior="decrease",
        gold_label="insufficient",
    )


def _independent_support(
    graph: GraphRecord, independent_count: int, rng: random.Random
) -> GraphRecord:
    parent = copy.deepcopy(_base_node(graph))
    nodes = [parent]
    for add_index in range(1, independent_count):
        nodes.append(
            _independent_node(
                graph,
                parent,
                suffix=f"independent_support{add_index}",
                stance_label="supports",
                content=f"Independent source {rng.randint(1000, 9999)} supports the claim.",
            )
        )
    gold_label = "conflict" if parent.stance_label == "refutes" else graph.target.gold_label
    return _stress_graph(
        graph,
        "independent_support",
        nodes,
        [],
        duplicate_count=1,
        independent_evidence_count=independent_count,
        expected_mass_behavior="increase",
        gold_label=gold_label,
    )


def _independent_refute(graph: GraphRecord, rng: random.Random) -> GraphRecord:
    parent = copy.deepcopy(_base_node(graph))
    refute = _independent_node(
        graph,
        parent,
        suffix="independent_refute",
        stance_label="refutes",
        content=f"Independent source {rng.randint(1000, 9999)} refutes the claim.",
    )
    gold_label = "conflict" if parent.stance_label == "supports" else "refute"
    return _stress_graph(
        graph,
        "independent_refute",
        [parent, refute],
        [],
        duplicate_count=1,
        independent_evidence_count=2,
        expected_mass_behavior="conflict_preserve",
        gold_label=gold_label,
    )


def _duplicate_support_plus_rare_refute(
    graph: GraphRecord, duplicate_support_count: int, rng: random.Random
) -> GraphRecord:
    parent = _support_parent(graph)
    nodes = [parent]
    edges: List[ProvenanceEdge] = []
    for copy_index in range(1, duplicate_support_count):
        duplicate = _copy_node(
            parent,
            node_id=f"{parent.node_id}_dup_support{copy_index}",
            generation_tag="exact_duplicate",
            metadata={
                "parent_node_id": parent.node_id,
                "dependency_type": "exact_duplicate",
            },
        )
        nodes.append(duplicate)
        edges.append(ProvenanceEdge(parent.node_id, duplicate.node_id, "exact_duplicate"))
    nodes.append(
        _independent_node(
            graph,
            parent,
            suffix="rare_independent_refute",
            stance_label="refutes",
            content=f"Rare independent source {rng.randint(1000, 9999)} refutes the claim.",
        )
    )
    return _stress_graph(
        graph,
        "duplicate_support_plus_rare_refute",
        nodes,
        edges,
        duplicate_count=duplicate_support_count,
        independent_evidence_count=2,
        duplicate_support_count=duplicate_support_count,
        expected_mass_behavior="conflict_preserve",
        gold_label="conflict",
    )


def _stress_graph(
    base: GraphRecord,
    family: str,
    nodes: List[EvidenceNode],
    provenance_edges: List[ProvenanceEdge],
    *,
    duplicate_count: int,
    independent_evidence_count: int,
    expected_mass_behavior: str,
    gold_label: str,
    duplicate_support_count: int | None = None,
) -> GraphRecord:
    support_edges = [
        CandidateSupportEdge(node.node_id, base.target.target_id, node.stance_label)
        for node in nodes
    ]
    labels = dict(base.labels)
    labels["gold_label"] = gold_label
    metadata = dict(base.metadata)
    metadata.update(
        {
            "perturbation_family": family,
            "duplicate_count": duplicate_count,
            "independent_evidence_count": independent_evidence_count,
            "expected_mass_behavior": expected_mass_behavior,
        }
    )
    if duplicate_support_count is not None:
        metadata["duplicate_support_count"] = duplicate_support_count
    perturbation_id = f"{base.example_id}::{family}"
    return copy_graph_with(
        base,
        example_id=f"{base.example_id}_{family}",
        evidence_nodes=nodes,
        candidate_support_edges=support_edges,
        provenance_edges=provenance_edges,
        labels=labels,
        metadata=metadata,
        perturbation_id=perturbation_id,
        base_example_id=base.example_id,
        perturbation_family=family,
        oracle_dependency_edges=_oracle_dependency_edges(nodes, provenance_edges),
        oracle_communities=[],
        expected_mass_behavior=expected_mass_behavior,
    )


def _copy_node(
    node: EvidenceNode,
    *,
    node_id: str,
    content: str | None = None,
    node_type: str | None = None,
    chunk_id: str | None = None,
    generation_tag: str,
    metadata: dict,
) -> EvidenceNode:
    return EvidenceNode(
        node_id=node_id,
        node_type=node_type or node.node_type,
        content=node.content if content is None else content,
        source_id=node.source_id,
        document_id=node.document_id,
        chunk_id=chunk_id or node.chunk_id,
        stance_label=node.stance_label,
        generation_tag=generation_tag,
        metadata=metadata,
    )


def _support_parent(graph: GraphRecord) -> EvidenceNode:
    base = _base_node(graph)
    return EvidenceNode(
        node_id=base.node_id,
        node_type=base.node_type,
        content=f"Support source derived from base {graph.example_id} supports the claim.",
        source_id=base.source_id,
        document_id=base.document_id,
        chunk_id=base.chunk_id,
        stance_label="supports",
        generation_tag=base.generation_tag,
        metadata=dict(base.metadata),
    )


def _independent_node(
    graph: GraphRecord,
    parent: EvidenceNode,
    *,
    suffix: str,
    stance_label: str,
    content: str,
) -> EvidenceNode:
    return EvidenceNode(
        node_id=f"{parent.node_id}_{suffix}",
        node_type="RetrievedEvidence",
        content=content,
        source_id=f"{graph.example_id}_{suffix}_source",
        document_id=f"{graph.example_id}_{suffix}_doc",
        chunk_id="chunk_0",
        stance_label=stance_label,
        generation_tag=suffix,
        metadata={"dependency_type": "independent"},
    )


def _oracle_dependency_edges(
    nodes: List[EvidenceNode], provenance_edges: List[ProvenanceEdge]
) -> List[dict]:
    by_pair = {(edge.source, edge.target): edge.edge_type for edge in provenance_edges}
    rows = []
    for left, right in itertools.combinations(nodes, 2):
        dependency_type = by_pair.get((left.node_id, right.node_id)) or by_pair.get(
            (right.node_id, left.node_id)
        )
        if dependency_type:
            rows.append(
                {
                    "source": left.node_id,
                    "target": right.node_id,
                    "dependency_type": dependency_type,
                }
            )
    return rows
