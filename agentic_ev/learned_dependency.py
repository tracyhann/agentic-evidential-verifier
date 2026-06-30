from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from agentic_ev.oracle import build_oracle_dependencies
from agentic_ev.schema import EvidenceNode, GraphRecord


@dataclass(frozen=True)
class LearnedDependencyResult:
    node_ids: List[str]
    dependency_matrix: List[List[float]]
    communities: List[List[str]]
    community_by_node: Dict[str, int]
    effective_independent_count: int
    has_independent_conflict: bool


@dataclass
class TrainedDependencyEstimator:
    weights: List[float]
    feature_dim: int
    threshold: float = 0.5
    training_metadata: Dict[str, object] = field(default_factory=dict)

    def predict_dependency_score(
        self, graph: GraphRecord, left: EvidenceNode, right: EvidenceNode
    ) -> float:
        features = _pair_features(graph, left, right, self.feature_dim)
        logit = sum(self.weights[index] * value for index, value in features)
        return _sigmoid(logit)

    def to_dict(self) -> dict:
        return {
            "model_type": "hashed_pair_logistic_dependency",
            "feature_dim": self.feature_dim,
            "threshold": self.threshold,
            "weights": self.weights,
            "training_metadata": dict(self.training_metadata),
        }

    def write(self, path: str | Path) -> None:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


def train_dependency_estimator(
    graphs: Iterable[GraphRecord],
    *,
    epochs: int = 30,
    learning_rate: float = 0.3,
    feature_dim: int = 128,
    threshold: float = 0.5,
    l2: float = 0.0001,
) -> TrainedDependencyEstimator:
    examples = []
    for graph in graphs:
        oracle = build_oracle_dependencies(graph)
        for left, right in combinations(graph.evidence_nodes, 2):
            label = (
                oracle.community_by_node[left.node_id]
                == oracle.community_by_node[right.node_id]
            )
            examples.append((graph, left, right, 1.0 if label else 0.0))
    if not examples:
        raise ValueError("cannot train dependency estimator without evidence pairs")

    weights = [0.0 for _ in range(feature_dim)]
    for _epoch in range(max(1, epochs)):
        for graph, left, right, label in examples:
            features = _pair_features(graph, left, right, feature_dim)
            score = _sigmoid(sum(weights[index] * value for index, value in features))
            error = score - label
            for index, value in features:
                weights[index] -= learning_rate * (
                    error * value + l2 * weights[index]
                )

    return TrainedDependencyEstimator(
        weights=weights,
        feature_dim=feature_dim,
        threshold=threshold,
        training_metadata={
            "trained": True,
            "training_pairs": len(examples),
            "epochs": epochs,
            "learning_rate": learning_rate,
            "feature_dim": feature_dim,
            "model": "hashed_pair_logistic",
        },
    )


def build_learned_dependency_result(
    graph: GraphRecord,
    estimator: TrainedDependencyEstimator,
    *,
    threshold: float | None = None,
) -> LearnedDependencyResult:
    threshold = estimator.threshold if threshold is None else threshold
    nodes = graph.evidence_nodes
    node_ids = [node.node_id for node in nodes]
    index_by_id = {node_id: index for index, node_id in enumerate(node_ids)}
    dsu = _DisjointSet(node_ids)
    matrix = [[0.0 for _ in nodes] for _ in nodes]
    for index in range(len(nodes)):
        matrix[index][index] = 1.0
    for left_index, left in enumerate(nodes):
        for right_index in range(left_index + 1, len(nodes)):
            right = nodes[right_index]
            score = estimator.predict_dependency_score(graph, left, right)
            matrix[left_index][right_index] = score
            matrix[right_index][left_index] = score
            if score >= threshold:
                dsu.union(left.node_id, right.node_id)

    grouped: Dict[str, List[str]] = {}
    for node_id in node_ids:
        grouped.setdefault(dsu.find(node_id), []).append(node_id)
    communities = sorted(
        [sorted(group, key=index_by_id.get) for group in grouped.values()],
        key=lambda group: index_by_id[group[0]] if group else 0,
    )
    community_by_node = {
        node_id: community_index
        for community_index, group in enumerate(communities)
        for node_id in group
    }
    return LearnedDependencyResult(
        node_ids=node_ids,
        dependency_matrix=matrix,
        communities=communities,
        community_by_node=community_by_node,
        effective_independent_count=len(communities),
        has_independent_conflict=_has_independent_conflict(nodes, community_by_node),
    )


def learned_dependency_pair_records(
    graphs: Iterable[GraphRecord], estimator: TrainedDependencyEstimator
) -> List[dict]:
    records: List[dict] = []
    for graph in graphs:
        oracle = build_oracle_dependencies(graph)
        for left, right in combinations(graph.evidence_nodes, 2):
            score = estimator.predict_dependency_score(graph, left, right)
            predicted_same = score >= estimator.threshold
            records.append(
                {
                    "base_example_id": graph.base_example_id or graph.example_id,
                    "perturbation_id": graph.perturbation_id or graph.example_id,
                    "perturbation_family": graph.perturbation_family or "base",
                    "estimator": "trained_lightweight",
                    "left_node_id": left.node_id,
                    "right_node_id": right.node_id,
                    "uses_forbidden_features": False,
                    "predicted_dependency_score": score,
                    "predicted_same_community": predicted_same,
                    "oracle_dependency_type": oracle.dependency_types[
                        (left.node_id, right.node_id)
                    ],
                    "oracle_dependency_score": oracle.dependency_matrix[
                        oracle.node_ids.index(left.node_id)
                    ][oracle.node_ids.index(right.node_id)],
                    "oracle_same_community": oracle.community_by_node[left.node_id]
                    == oracle.community_by_node[right.node_id],
                }
            )
    return records


def learned_dependency_metrics(records: List[dict]) -> List[dict]:
    return [_metric_row("all", records)]


def learned_dependency_report(
    records: List[dict],
    metrics: List[dict],
    estimator: TrainedDependencyEstimator,
) -> str:
    metric = metrics[0] if metrics else {}
    return "\n".join(
        [
            "# Learned Dependency Estimator Report",
            "",
            "Trained dependency estimator: yes",
            "Estimator type: hashed pair logistic classifier",
            "Uses dataset identity: no",
            "Uses perturbation family as input: no",
            f"Training pairs: {estimator.training_metadata.get('training_pairs', 0)}",
            f"Epochs: {estimator.training_metadata.get('epochs', 0)}",
            f"Pair records: {len(records)}",
            f"Same-community accuracy: {metric.get('same_community_accuracy', 0.0)}",
            f"Same-community F1: {metric.get('same_community_f1', 0.0)}",
            f"Dependency score MAE: {metric.get('dependency_score_mae', 0.0)}",
            "",
            "Labels come from controlled dependency stress applied to real base graphs.",
            "This is a lightweight trained estimator, not a large neural verifier.",
            "",
        ]
    )


def _metric_row(group: str, records: List[dict]) -> dict:
    if not records:
        return {
            "group": group,
            "pair_count": 0,
            "same_community_accuracy": 0.0,
            "same_community_f1": 0.0,
            "dependency_score_mae": 0.0,
        }
    accuracy = sum(
        bool(record["predicted_same_community"]) == bool(record["oracle_same_community"])
        for record in records
    ) / len(records)
    f1 = _binary_f1(
        [bool(record["oracle_same_community"]) for record in records],
        [bool(record["predicted_same_community"]) for record in records],
    )
    mae = sum(
        abs(
            float(record["oracle_dependency_score"])
            - float(record["predicted_dependency_score"])
        )
        for record in records
    ) / len(records)
    return {
        "group": group,
        "pair_count": len(records),
        "same_community_accuracy": accuracy,
        "same_community_f1": f1,
        "dependency_score_mae": mae,
    }


def _pair_features(
    graph: GraphRecord,
    left: EvidenceNode,
    right: EvidenceNode,
    feature_dim: int,
) -> List[Tuple[int, float]]:
    values: Dict[int, float] = {0: 1.0}
    _add_bool(values, feature_dim, "same_content", _normalise(left.content) == _normalise(right.content))
    _add_bool(values, feature_dim, "same_source", bool(left.source_id and left.source_id == right.source_id))
    _add_bool(values, feature_dim, "same_document", bool(left.document_id and left.document_id == right.document_id))
    _add_bool(
        values,
        feature_dim,
        "parent_link",
        left.metadata.get("parent_node_id") == right.node_id
        or right.metadata.get("parent_node_id") == left.node_id,
    )
    _add_bool(values, feature_dim, "explicit_provenance", _has_provenance_edge(graph, left.node_id, right.node_id))
    _add_bool(values, feature_dim, "same_node_type", left.node_type == right.node_type)
    _add_bool(values, feature_dim, "opposite_stance", {left.stance_label, right.stance_label} == {"supports", "refutes"})
    _add_value(values, feature_dim, "jaccard", _jaccard(left.content, right.content))
    _add_value(values, feature_dim, "length_ratio", _length_ratio(left.content, right.content))
    for tag in (left.generation_tag, right.generation_tag):
        if tag:
            _add(values, feature_dim, f"generation_tag:{tag}", 0.25)
    norm = math.sqrt(sum(value * value for value in values.values())) or 1.0
    return sorted((index, value / norm) for index, value in values.items())


def _add_bool(
    values: Dict[int, float], feature_dim: int, name: str, enabled: bool
) -> None:
    _add(values, feature_dim, f"{name}:{'yes' if enabled else 'no'}", 1.0)


def _add_value(
    values: Dict[int, float], feature_dim: int, name: str, value: float
) -> None:
    _add(values, feature_dim, name, value)


def _add(values: Dict[int, float], feature_dim: int, key: str, amount: float) -> None:
    index = _hash_index(key, feature_dim)
    values[index] = values.get(index, 0.0) + amount


def _hash_index(value: str, feature_dim: int) -> int:
    if feature_dim < 2:
        raise ValueError("feature_dim must be at least 2")
    return 1 + (int(sha256(value.encode("utf-8")).hexdigest()[:12], 16) % (feature_dim - 1))


def _has_provenance_edge(graph: GraphRecord, left_id: str, right_id: str) -> bool:
    return any({edge.source, edge.target} == {left_id, right_id} for edge in graph.provenance_edges)


def _normalise(text: str) -> str:
    return " ".join(text.lower().split())


def _tokens(text: str) -> set[str]:
    cleaned = "".join(char if char.isalnum() else " " for char in text.lower())
    return {token for token in cleaned.split() if token}


def _jaccard(left: str, right: str) -> float:
    left_tokens = _tokens(left)
    right_tokens = _tokens(right)
    if not left_tokens and not right_tokens:
        return 1.0
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def _length_ratio(left: str, right: str) -> float:
    left_len = max(1, len(left.split()))
    right_len = max(1, len(right.split()))
    return min(left_len, right_len) / max(left_len, right_len)


def _sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def _binary_f1(gold: List[bool], predicted: List[bool]) -> float:
    tp = sum(1 for g, p in zip(gold, predicted) if g and p)
    fp = sum(1 for g, p in zip(gold, predicted) if not g and p)
    fn = sum(1 for g, p in zip(gold, predicted) if g and not p)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    if precision + recall == 0.0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def _has_independent_conflict(
    nodes: List[EvidenceNode], community_by_node: Dict[str, int]
) -> bool:
    support = {
        community_by_node[node.node_id]
        for node in nodes
        if node.stance_label == "supports"
    }
    refute = {
        community_by_node[node.node_id]
        for node in nodes
        if node.stance_label == "refutes"
    }
    return any(left != right for left in support for right in refute)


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
