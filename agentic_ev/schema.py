from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional

STATES = ("support", "refute", "insufficient", "conflict")
STANCE_LABELS = ("supports", "refutes", "insufficient_for", "conflicting", "mentions")
NODE_TYPES = (
    "RetrievedEvidence",
    "QAAnswer",
    "GeneratedAnswerSpan",
    "MemorySummary",
    "IntermediateClaim",
    "MissingEvidencePlaceholder",
    "UserInstruction",
    "AgentMessage",
    "ToolCall",
    "ToolResult",
    "DatabaseBeforeState",
    "DatabaseAfterState",
    "PolicyClause",
    "FinalValidatorResult",
)


class ValidationError(ValueError):
    """Raised when a graph record fails schema validation."""


@dataclass(frozen=True)
class Target:
    target_id: str
    target_type: str
    content: str
    gold_label: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "target_id": self.target_id,
            "target_type": self.target_type,
            "content": self.content,
            "gold_label": self.gold_label,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Target":
        return cls(
            target_id=str(data["target_id"]),
            target_type=str(data["target_type"]),
            content=str(data["content"]),
            gold_label=str(data["gold_label"]),
        )


@dataclass(frozen=True)
class EvidenceNode:
    node_id: str
    node_type: str
    content: str
    source_id: Optional[str] = None
    document_id: Optional[str] = None
    chunk_id: Optional[str] = None
    stance_label: str = "mentions"
    generation_tag: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "node_type": self.node_type,
            "content": self.content,
            "source_id": self.source_id,
            "document_id": self.document_id,
            "chunk_id": self.chunk_id,
            "stance_label": self.stance_label,
            "generation_tag": self.generation_tag,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvidenceNode":
        return cls(
            node_id=str(data["node_id"]),
            node_type=str(data["node_type"]),
            content=str(data["content"]),
            source_id=data.get("source_id"),
            document_id=data.get("document_id"),
            chunk_id=data.get("chunk_id"),
            stance_label=str(data.get("stance_label", "mentions")),
            generation_tag=data.get("generation_tag"),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass(frozen=True)
class CandidateSupportEdge:
    source: str
    target: str
    edge_type: str

    def to_dict(self) -> Dict[str, Any]:
        return {"source": self.source, "target": self.target, "edge_type": self.edge_type}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CandidateSupportEdge":
        return cls(
            source=str(data["source"]),
            target=str(data["target"]),
            edge_type=str(data["edge_type"]),
        )


@dataclass(frozen=True)
class ProvenanceEdge:
    source: str
    target: str
    edge_type: str

    def to_dict(self) -> Dict[str, Any]:
        return {"source": self.source, "target": self.target, "edge_type": self.edge_type}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ProvenanceEdge":
        return cls(
            source=str(data["source"]),
            target=str(data["target"]),
            edge_type=str(data["edge_type"]),
        )


@dataclass(frozen=True)
class GraphRecord:
    example_id: str
    target: Target
    evidence_nodes: List[EvidenceNode]
    candidate_support_edges: List[CandidateSupportEdge]
    provenance_edges: List[ProvenanceEdge]
    labels: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    perturbation_id: Optional[str] = None
    base_example_id: Optional[str] = None
    perturbation_family: Optional[str] = None
    oracle_dependency_edges: List[Dict[str, Any]] = field(default_factory=list)
    oracle_communities: List[List[str]] = field(default_factory=list)
    expected_mass_behavior: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "example_id": self.example_id,
            "target": self.target.to_dict(),
            "evidence_nodes": [node.to_dict() for node in self.evidence_nodes],
            "candidate_support_edges": [
                edge.to_dict() for edge in self.candidate_support_edges
            ],
            "provenance_edges": [edge.to_dict() for edge in self.provenance_edges],
            "labels": dict(self.labels),
            "metadata": dict(self.metadata),
            "perturbation_id": self.perturbation_id,
            "base_example_id": self.base_example_id,
            "perturbation_family": self.perturbation_family,
            "oracle_dependency_edges": list(self.oracle_dependency_edges),
            "oracle_communities": [list(group) for group in self.oracle_communities],
            "expected_mass_behavior": self.expected_mass_behavior,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GraphRecord":
        return cls(
            example_id=str(data["example_id"]),
            target=Target.from_dict(data["target"]),
            evidence_nodes=[
                EvidenceNode.from_dict(node) for node in data.get("evidence_nodes", [])
            ],
            candidate_support_edges=[
                CandidateSupportEdge.from_dict(edge)
                for edge in data.get("candidate_support_edges", [])
            ],
            provenance_edges=[
                ProvenanceEdge.from_dict(edge) for edge in data.get("provenance_edges", [])
            ],
            labels=dict(data.get("labels", {})),
            metadata=dict(data.get("metadata", {})),
            perturbation_id=data.get("perturbation_id"),
            base_example_id=data.get("base_example_id"),
            perturbation_family=data.get("perturbation_family"),
            oracle_dependency_edges=list(data.get("oracle_dependency_edges", [])),
            oracle_communities=[
                list(group) for group in data.get("oracle_communities", [])
            ],
            expected_mass_behavior=data.get("expected_mass_behavior"),
        )


def graph_from_dict(data: Dict[str, Any], validate: bool = False) -> GraphRecord:
    graph = GraphRecord.from_dict(data)
    if validate:
        errors = validate_graph_record(graph)
        if errors:
            raise ValidationError("; ".join(errors))
    return graph


def validate_graph_record(graph: GraphRecord | Dict[str, Any]) -> List[str]:
    if isinstance(graph, dict):
        try:
            graph = GraphRecord.from_dict(graph)
        except (KeyError, TypeError, ValueError) as exc:
            return [f"invalid graph record: {exc}"]

    errors: List[str] = []
    if not graph.example_id:
        errors.append("example_id is required")
    if not graph.target.target_id:
        errors.append("target.target_id is required")
    if graph.target.gold_label not in STATES:
        errors.append(f"target.gold_label must be one of {STATES}")

    node_ids = [node.node_id for node in graph.evidence_nodes]
    duplicate_ids = _duplicates(node_ids)
    for node_id in duplicate_ids:
        errors.append(f"duplicate evidence node_id: {node_id}")

    node_id_set = set(node_ids)
    for node in graph.evidence_nodes:
        if not node.node_id:
            errors.append("evidence node_id is required")
        if node.node_type not in NODE_TYPES:
            errors.append(f"{node.node_id} has unknown node_type {node.node_type}")
        if not node.content:
            errors.append(f"{node.node_id} content is required")
        if node.stance_label not in STANCE_LABELS:
            errors.append(f"{node.node_id} has unknown stance_label {node.stance_label}")

    for edge in graph.candidate_support_edges:
        if edge.source not in node_id_set:
            errors.append(f"candidate edge source not found: {edge.source}")
        if edge.target != graph.target.target_id:
            errors.append(f"candidate edge target not found: {edge.target}")

    for edge in graph.provenance_edges:
        if edge.source not in node_id_set:
            errors.append(f"provenance edge source not found: {edge.source}")
        if edge.target not in node_id_set:
            errors.append(f"provenance edge target not found: {edge.target}")

    return errors


def assert_valid_graph(graph: GraphRecord) -> None:
    errors = validate_graph_record(graph)
    if errors:
        raise ValidationError("; ".join(errors))


def _duplicates(values: Iterable[str]) -> List[str]:
    seen = set()
    duplicates = []
    for value in values:
        if value in seen and value not in duplicates:
            duplicates.append(value)
        seen.add(value)
    return duplicates
