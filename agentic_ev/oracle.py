from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from typing import Dict, Iterable, List, Tuple

from agentic_ev.schema import EvidenceNode, GraphRecord

DEPENDENCY_SCORES = {
    "self": 1.0,
    "exact_duplicate": 1.0,
    "derived_summary": 0.9,
    "memory_reuse": 0.9,
    "intermediate_claim_reuse": 0.85,
    "same_source": 0.6,
    "weakly_related": 0.25,
    "independent": 0.0,
    "independent_conflict": 0.0,
}

GROUPING_TYPES = {
    "exact_duplicate",
    "derived_summary",
    "memory_reuse",
    "intermediate_claim_reuse",
    "same_source",
}


@dataclass(frozen=True)
class OracleDependencyResult:
    node_ids: List[str]
    dependency_matrix: List[List[float]]
    dependency_types: Dict[Tuple[str, str], str]
    communities: List[List[str]]
    community_by_node: Dict[str, int]
    effective_independent_count: int
    has_independent_conflict: bool


class _DisjointSet:
    def __init__(self, values: List[str]) -> None:
        self.parent = {value: value for value in values}

    def find(self, value: str) -> str:
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, left: str, right: str) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


def build_oracle_dependencies(graph: GraphRecord) -> OracleDependencyResult:
    nodes = graph.evidence_nodes
    node_ids = [node.node_id for node in nodes]
    index_by_id = {node_id: index for index, node_id in enumerate(node_ids)}
    edge_types = _provenance_edge_types(graph)
    dsu = _DisjointSet(node_ids)
    dependency_types: Dict[Tuple[str, str], str] = {}
    matrix = [[0.0 for _ in nodes] for _ in nodes]

    for left in nodes:
        left_index = index_by_id[left.node_id]
        matrix[left_index][left_index] = 1.0
        dependency_types[(left.node_id, left.node_id)] = "self"

    for left_index, left in enumerate(nodes):
        for right_index in range(left_index + 1, len(nodes)):
            right = nodes[right_index]
            dependency_type = _dependency_type(left, right, edge_types)
            score = DEPENDENCY_SCORES[dependency_type]
            matrix[left_index][right_index] = score
            matrix[right_index][left_index] = score
            dependency_types[(left.node_id, right.node_id)] = dependency_type
            dependency_types[(right.node_id, left.node_id)] = dependency_type
            if dependency_type in GROUPING_TYPES:
                dsu.union(left.node_id, right.node_id)

    grouped: Dict[str, List[str]] = {}
    for node_id in node_ids:
        grouped.setdefault(dsu.find(node_id), []).append(node_id)
    communities = sorted(
        [sorted(group, key=index_by_id.get) for group in grouped.values()],
        key=lambda group: index_by_id[group[0]],
    )
    community_by_node = {
        node_id: community_index
        for community_index, group in enumerate(communities)
        for node_id in group
    }
    has_conflict = _has_independent_conflict(nodes, communities, community_by_node)
    return OracleDependencyResult(
        node_ids=node_ids,
        dependency_matrix=matrix,
        dependency_types=dependency_types,
        communities=communities,
        community_by_node=community_by_node,
        effective_independent_count=len(communities),
        has_independent_conflict=has_conflict,
    )


def oracle_dependency_records(graphs: Iterable[GraphRecord]) -> List[dict]:
    return [oracle_dependency_record(graph) for graph in graphs]


def oracle_dependency_record(graph: GraphRecord) -> dict:
    oracle = build_oracle_dependencies(graph)
    dependency_pairs = []
    for left_index, left_id in enumerate(oracle.node_ids):
        for right_index in range(left_index + 1, len(oracle.node_ids)):
            right_id = oracle.node_ids[right_index]
            dependency_pairs.append(
                {
                    "source": left_id,
                    "target": right_id,
                    "dependency_type": oracle.dependency_types[(left_id, right_id)],
                    "dependency_score": oracle.dependency_matrix[left_index][right_index],
                    "same_community": (
                        oracle.community_by_node[left_id]
                        == oracle.community_by_node[right_id]
                    ),
                }
            )
    return {
        "base_example_id": graph.base_example_id or graph.example_id,
        "perturbation_id": graph.perturbation_id or graph.example_id,
        "perturbation_family": graph.perturbation_family or "base",
        "node_ids": oracle.node_ids,
        "dependency_matrix": oracle.dependency_matrix,
        "dependency_pairs": dependency_pairs,
        "communities": oracle.communities,
        "community_by_node": oracle.community_by_node,
        "effective_independent_count": oracle.effective_independent_count,
        "has_independent_conflict": oracle.has_independent_conflict,
    }


def oracle_dependency_report(records: List[dict]) -> str:
    symmetric = all(_matrix_is_symmetric(record["dependency_matrix"]) for record in records)
    diagonal_ok = all(
        all(row[index] == 1.0 for index, row in enumerate(record["dependency_matrix"]))
        for record in records
    )
    duplicate_records = [
        record for record in records if str(record["perturbation_family"]).startswith("duplicate_x")
    ]
    duplicate_grouping = all(
        int(record["effective_independent_count"]) == 1 for record in duplicate_records
    )
    conflict_records = [
        record
        for record in records
        if _has_independent_conflict_pair(record)
        or record["perturbation_family"] == "duplicate_support_plus_rare_refute"
    ]
    conflict_preserved = all(
        bool(record["has_independent_conflict"]) for record in conflict_records
    )
    pair_type_counts: Dict[str, int] = {}
    for record in records:
        for pair in record["dependency_pairs"]:
            key = str(pair["dependency_type"])
            pair_type_counts[key] = pair_type_counts.get(key, 0) + 1
    lines = [
        "# Oracle Dependency Report",
        "",
        f"Records: {len(records)}",
        f"Symmetric matrices: {'yes' if symmetric else 'no'}",
        f"Diagonal convention D_ii = 1.0: {'yes' if diagonal_ok else 'no'}",
        f"Duplicate grouping: {'yes' if duplicate_grouping else 'no'}",
        f"Independent conflict preserved: {'yes' if conflict_preserved else 'no'}",
        "",
        "## Pair Type Counts",
        "",
    ]
    for dependency_type, count in sorted(pair_type_counts.items()):
        lines.append(f"- {dependency_type}: {count}")
    lines.extend(
        [
            "",
            "Oracle dependencies are deterministic labels from synthetic provenance and metadata.",
            "They are an upper-bound signal, not learned dependency predictions.",
            "",
        ]
    )
    return "\n".join(lines)


def _provenance_edge_types(graph: GraphRecord) -> Dict[Tuple[str, str], str]:
    edge_types: Dict[Tuple[str, str], str] = {}
    for edge in graph.provenance_edges:
        edge_types[(edge.source, edge.target)] = edge.edge_type
        edge_types[(edge.target, edge.source)] = edge.edge_type
    return edge_types


def _matrix_is_symmetric(matrix: List[List[float]]) -> bool:
    for row_index, row in enumerate(matrix):
        for col_index, value in enumerate(row):
            if matrix[col_index][row_index] != value:
                return False
    return True


def _has_independent_conflict_pair(record: dict) -> bool:
    return any(
        pair["dependency_type"] == "independent_conflict"
        for pair in record["dependency_pairs"]
    )


def _dependency_type(
    left: EvidenceNode,
    right: EvidenceNode,
    edge_types: Dict[Tuple[str, str], str],
) -> str:
    edge_type = edge_types.get((left.node_id, right.node_id))
    if edge_type in DEPENDENCY_SCORES:
        return edge_type
    if _content_hash(left.content) == _content_hash(right.content):
        return "exact_duplicate"
    left_parent = left.metadata.get("parent_node_id")
    right_parent = right.metadata.get("parent_node_id")
    if left_parent == right.node_id or right_parent == left.node_id:
        return str(
            left.metadata.get("dependency_type")
            or right.metadata.get("dependency_type")
            or "derived_summary"
        )
    if (
        left.source_id
        and right.source_id
        and left.document_id
        and right.document_id
        and left.source_id == right.source_id
        and left.document_id == right.document_id
    ):
        return "same_source"
    if _opposite_stance(left, right):
        return "independent_conflict"
    return "independent"


def _has_independent_conflict(
    nodes: List[EvidenceNode],
    communities: List[List[str]],
    community_by_node: Dict[str, int],
) -> bool:
    stance_by_community: Dict[int, set] = {index: set() for index in range(len(communities))}
    for node in nodes:
        stance_by_community[community_by_node[node.node_id]].add(node.stance_label)
    support_communities = {
        community for community, stances in stance_by_community.items() if "supports" in stances
    }
    refute_communities = {
        community for community, stances in stance_by_community.items() if "refutes" in stances
    }
    return any(left != right for left in support_communities for right in refute_communities)


def _opposite_stance(left: EvidenceNode, right: EvidenceNode) -> bool:
    return {left.stance_label, right.stance_label} == {"supports", "refutes"}


def _content_hash(text: str) -> str:
    return sha256(" ".join(text.lower().split()).encode("utf-8")).hexdigest()
