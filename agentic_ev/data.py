from __future__ import annotations

import random
from typing import List

from agentic_ev.schema import (
    CandidateSupportEdge,
    EvidenceNode,
    GraphRecord,
    ProvenanceEdge,
    Target,
)

LABEL_PATTERN = (
    "support",
    "support",
    "support",
    "support",
    "refute",
    "refute",
    "refute",
    "insufficient",
    "insufficient",
    "conflict",
)


def make_base_graphs(count: int = 300, seed: int = 20260625) -> List[GraphRecord]:
    rng = random.Random(seed)
    graphs: List[GraphRecord] = []
    for index in range(count):
        label = LABEL_PATTERN[index % len(LABEL_PATTERN)]
        example_id = f"base_{index:04d}"
        target = Target(
            target_id=f"t{index}",
            target_type="Claim",
            content=f"Synthetic claim {index}: policy outcome statement.",
            gold_label=label,
        )
        stance = _stance_for_label(label)
        node = EvidenceNode(
            node_id=f"e{index}_0",
            node_type="RetrievedEvidence",
            content=_evidence_text(index, label, rng),
            source_id=f"source_{index:04d}",
            document_id=f"doc_{index:04d}",
            chunk_id="chunk_0",
            stance_label=stance,
            generation_tag="synthetic_base",
            metadata={"is_base_evidence": True},
        )
        graph = GraphRecord(
            example_id=example_id,
            target=target,
            evidence_nodes=[node],
            candidate_support_edges=[
                CandidateSupportEdge(
                    source=node.node_id,
                    target=target.target_id,
                    edge_type=stance,
                )
            ],
            provenance_edges=[],
            labels={
                "gold_label": label,
                "split": _split_for_index(index),
                "source_dataset": "synthetic_initial_minimal",
            },
            metadata={
                "source_dataset": "synthetic_initial_minimal",
                "generation_seed": seed,
                "base_index": index,
            },
        )
        graphs.append(graph)
    return graphs


def _stance_for_label(label: str) -> str:
    if label == "support":
        return "supports"
    if label == "refute":
        return "refutes"
    if label == "conflict":
        return "conflicting"
    return "insufficient_for"


def _split_for_index(index: int) -> str:
    bucket = index % 10
    if bucket < 6:
        return "train"
    if bucket < 8:
        return "dev"
    return "test"


def _evidence_text(index: int, label: str, rng: random.Random) -> str:
    token = rng.randint(1000, 9999)
    if label == "support":
        return f"Source evidence {index} ({token}) supports the synthetic claim."
    if label == "refute":
        return f"Source evidence {index} ({token}) refutes the synthetic claim."
    if label == "conflict":
        return f"Source evidence {index} ({token}) reports disagreement about the claim."
    return f"Source evidence {index} ({token}) is relevant but insufficient."


def copy_graph_with(
    graph: GraphRecord,
    *,
    example_id: str | None = None,
    evidence_nodes: List[EvidenceNode] | None = None,
    candidate_support_edges: List[CandidateSupportEdge] | None = None,
    provenance_edges: List[ProvenanceEdge] | None = None,
    labels: dict | None = None,
    metadata: dict | None = None,
    perturbation_id: str | None = None,
    base_example_id: str | None = None,
    perturbation_family: str | None = None,
    oracle_dependency_edges: list | None = None,
    oracle_communities: list | None = None,
    expected_mass_behavior: str | None = None,
) -> GraphRecord:
    return GraphRecord(
        example_id=example_id or graph.example_id,
        target=graph.target,
        evidence_nodes=evidence_nodes if evidence_nodes is not None else graph.evidence_nodes,
        candidate_support_edges=(
            candidate_support_edges
            if candidate_support_edges is not None
            else graph.candidate_support_edges
        ),
        provenance_edges=(
            provenance_edges if provenance_edges is not None else graph.provenance_edges
        ),
        labels=labels if labels is not None else graph.labels,
        metadata=metadata if metadata is not None else graph.metadata,
        perturbation_id=perturbation_id,
        base_example_id=base_example_id,
        perturbation_family=perturbation_family,
        oracle_dependency_edges=oracle_dependency_edges or [],
        oracle_communities=oracle_communities or [],
        expected_mass_behavior=expected_mass_behavior,
    )
