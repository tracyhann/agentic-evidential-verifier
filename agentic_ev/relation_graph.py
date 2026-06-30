from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

from agentic_ev.schema import EvidenceNode, GraphRecord

RELATION_LABELS = (
    "exact_duplicate",
    "repeated_state",
    "derived_summary",
    "same_entity_related",
    "validated_by",
    "independent_support",
    "independent_refute",
    "independent_conflict",
    "unrelated",
)

REDUNDANCY_BY_LABEL = {
    "exact_duplicate": 1.0,
    "repeated_state": 1.0,
    "derived_summary": 0.85,
    "same_entity_related": 0.25,
    "validated_by": 0.1,
    "independent_support": 0.0,
    "independent_refute": 0.0,
    "independent_conflict": 0.0,
    "unrelated": 0.0,
}


@dataclass(frozen=True)
class DependencyRelation:
    source: str
    target: str
    label: str
    direction: str
    relation_scores: Dict[str, float]
    redundancy_score: float
    independent_conflict_score: float = 0.0

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "target": self.target,
            "label": self.label,
            "direction": self.direction,
            "relation_scores": dict(self.relation_scores),
            "redundancy_score": self.redundancy_score,
            "independent_conflict_score": self.independent_conflict_score,
        }


@dataclass(frozen=True)
class RelationGraph:
    graph_id: str
    node_ids: List[str]
    relations: List[DependencyRelation]
    communities: List[List[str]]
    community_by_node: Dict[str, int]

    def parents_by_child(self, node_id: str) -> List[DependencyRelation]:
        return [
            relation
            for relation in self.relations
            if relation.target == node_id and relation.direction == "left_to_right"
        ]

    @property
    def effective_independent_count(self) -> int:
        return len(self.communities)

    @property
    def has_independent_conflict(self) -> bool:
        return any(
            relation.label == "independent_conflict"
            and relation.independent_conflict_score > 0.0
            for relation in self.relations
        )

    def to_record(self, graph: GraphRecord) -> dict:
        return {
            "base_example_id": graph.base_example_id or graph.example_id,
            "perturbation_id": graph.perturbation_id or graph.example_id,
            "perturbation_family": graph.perturbation_family or "base",
            "node_ids": self.node_ids,
            "relations": [relation.to_dict() for relation in self.relations],
            "communities": self.communities,
            "community_by_node": self.community_by_node,
            "effective_independent_count": self.effective_independent_count,
            "has_independent_conflict": self.has_independent_conflict,
        }


def build_oracle_relation_graph(graph: GraphRecord) -> RelationGraph:
    nodes = graph.evidence_nodes
    node_ids = [node.node_id for node in nodes]
    relation_by_pair: Dict[Tuple[str, str, str], DependencyRelation] = {}
    node_by_id = {node.node_id: node for node in nodes}

    for edge in graph.provenance_edges:
        if edge.source not in node_by_id or edge.target not in node_by_id:
            continue
        label = _label_for_edge(edge.edge_type)
        relation_by_pair[(edge.source, edge.target, label)] = _relation(
            edge.source,
            edge.target,
            label,
            direction="left_to_right",
        )

    for node in nodes:
        parent_ids = list(node.metadata.get("parent_node_ids") or [])
        parent_id = node.metadata.get("parent_node_id")
        if parent_id and parent_id not in parent_ids:
            parent_ids.append(str(parent_id))
        for parent in parent_ids:
            if parent in node_by_id and parent != node.node_id:
                label = str(node.metadata.get("dependency_type") or "derived_summary")
                relation_by_pair[(parent, node.node_id, label)] = _relation(
                    parent,
                    node.node_id,
                    _label_for_edge(label),
                    direction="left_to_right",
                )

    for left_index, left in enumerate(nodes):
        for right in nodes[left_index + 1 :]:
            if _normalise(left.content) == _normalise(right.content):
                relation_by_pair[(left.node_id, right.node_id, "exact_duplicate")] = _relation(
                    left.node_id,
                    right.node_id,
                    "exact_duplicate",
                    direction="left_to_right",
                )
                continue
            if _same_entity(left, right):
                relation_by_pair[(left.node_id, right.node_id, "same_entity_related")] = _relation(
                    left.node_id,
                    right.node_id,
                    "same_entity_related",
                    direction="left_to_right",
                )
            if _opposite_stance(left, right):
                relation_by_pair[(left.node_id, right.node_id, "independent_conflict")] = _relation(
                    left.node_id,
                    right.node_id,
                    "independent_conflict",
                    direction="undirected",
                    independent_conflict_score=1.0,
                )

    relations = sorted(
        relation_by_pair.values(),
        key=lambda relation: (
            node_ids.index(relation.source) if relation.source in node_ids else 0,
            node_ids.index(relation.target) if relation.target in node_ids else 0,
            relation.label,
        ),
    )
    communities, community_by_node = _legacy_communities(node_ids, relations)
    return RelationGraph(
        graph_id=graph.perturbation_id or graph.example_id,
        node_ids=node_ids,
        relations=relations,
        communities=communities,
        community_by_node=community_by_node,
    )


def relation_records(graphs: Iterable[GraphRecord]) -> List[dict]:
    return [
        build_oracle_relation_graph(graph).to_record(graph)
        for graph in graphs
    ]


def relation_graph_report(records: List[dict]) -> str:
    counts: Dict[str, int] = {}
    multi_parent = 0
    for record in records:
        parents: Dict[str, set] = {}
        for relation in record["relations"]:
            counts[relation["label"]] = counts.get(relation["label"], 0) + 1
            if relation["direction"] == "left_to_right":
                parents.setdefault(relation["target"], set()).add(relation["source"])
        multi_parent += sum(1 for values in parents.values() if len(values) > 1)
    lines = [
        "# Dependency Relation Graph Report",
        "",
        f"Records: {len(records)}",
        f"Nodes with multiple dependency parents: {multi_parent}",
        "",
        "## Relation Counts",
        "",
    ]
    for label, count in sorted(counts.items()):
        lines.append(f"- {label}: {count}")
    lines.extend(
        [
            "",
            "Relation graphs allow one evidence node to have multiple typed dependency parents.",
            "",
        ]
    )
    return "\n".join(lines)


def _relation(
    source: str,
    target: str,
    label: str,
    *,
    direction: str,
    independent_conflict_score: float | None = None,
) -> DependencyRelation:
    if label not in RELATION_LABELS:
        label = "unrelated"
    scores = {candidate: 0.0 for candidate in RELATION_LABELS}
    scores[label] = 1.0
    if independent_conflict_score is None:
        independent_conflict_score = 1.0 if label == "independent_conflict" else 0.0
    return DependencyRelation(
        source=source,
        target=target,
        label=label,
        direction=direction,
        relation_scores=scores,
        redundancy_score=REDUNDANCY_BY_LABEL[label],
        independent_conflict_score=independent_conflict_score,
    )


def _label_for_edge(edge_type: str) -> str:
    return {
        "exact_duplicate": "exact_duplicate",
        "repeated_state": "repeated_state",
        "same_tool_result": "exact_duplicate",
        "derived_summary": "derived_summary",
        "memory_reuse": "derived_summary",
        "intermediate_claim_reuse": "derived_summary",
        "summarized_by": "derived_summary",
        "validated_by": "validated_by",
        "independent_conflict": "independent_conflict",
        "independent_support": "independent_support",
        "independent_refute": "independent_refute",
        "same_entity_related": "same_entity_related",
    }.get(edge_type, "unrelated")


def _legacy_communities(
    node_ids: List[str], relations: List[DependencyRelation]
) -> tuple[List[List[str]], Dict[str, int]]:
    parent = {node_id: node_id for node_id in node_ids}

    def find(node_id: str) -> str:
        if parent[node_id] != node_id:
            parent[node_id] = find(parent[node_id])
        return parent[node_id]

    def union(left: str, right: str) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    for relation in relations:
        if relation.redundancy_score >= 0.8:
            union(relation.source, relation.target)
    grouped: Dict[str, List[str]] = {}
    for node_id in node_ids:
        grouped.setdefault(find(node_id), []).append(node_id)
    index_by_id = {node_id: index for index, node_id in enumerate(node_ids)}
    communities = sorted(
        [sorted(group, key=index_by_id.get) for group in grouped.values()],
        key=lambda group: index_by_id[group[0]],
    )
    community_by_node = {
        node_id: community_index
        for community_index, group in enumerate(communities)
        for node_id in group
    }
    return communities, community_by_node


def _normalise(text: str) -> str:
    return " ".join(text.lower().split())


def _same_entity(left: EvidenceNode, right: EvidenceNode) -> bool:
    left_entity = left.metadata.get("entity_id")
    right_entity = right.metadata.get("entity_id")
    return bool(left_entity and right_entity and left_entity == right_entity)


def _opposite_stance(left: EvidenceNode, right: EvidenceNode) -> bool:
    return {left.stance_label, right.stance_label} == {"supports", "refutes"}
