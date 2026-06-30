from __future__ import annotations

import csv
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from typing import Iterable, List

from agentic_ev.oracle import DEPENDENCY_SCORES, GROUPING_TYPES, build_oracle_dependencies
from agentic_ev.schema import EvidenceNode, GraphRecord

HELD_OUT_FAMILIES = {
    "paraphrase_duplicate",
    "memory_summary",
    "duplicate_support_plus_rare_refute",
}


def dependency_estimator_records(graphs: Iterable[GraphRecord]) -> List[dict]:
    records: List[dict] = []
    for graph in graphs:
        for left, right in combinations(graph.evidence_nodes, 2):
            records.append(rule_dependency_pair_record(graph, left, right))
    return records


def rule_dependency_pair_record(
    graph: GraphRecord,
    left: EvidenceNode,
    right: EvidenceNode,
    *,
    estimator: str = "rule_full",
) -> dict:
    oracle = build_oracle_dependencies(graph)
    left_index = oracle.node_ids.index(left.node_id)
    right_index = oracle.node_ids.index(right.node_id)
    predicted_type = _predict_dependency_type(graph, left, right)
    predicted_score = DEPENDENCY_SCORES[predicted_type]
    oracle_type = oracle.dependency_types[(left.node_id, right.node_id)]
    oracle_score = oracle.dependency_matrix[left_index][right_index]
    input_features = _input_features(graph, left, right)
    return {
        "base_example_id": graph.base_example_id or graph.example_id,
        "perturbation_id": graph.perturbation_id or graph.example_id,
        "perturbation_family": graph.perturbation_family or "base",
        "estimator": estimator,
        "left_node_id": left.node_id,
        "right_node_id": right.node_id,
        "input_features": input_features,
        "uses_forbidden_features": False,
        "predicted_dependency_type": predicted_type,
        "predicted_dependency_score": predicted_score,
        "predicted_same_community": predicted_type in GROUPING_TYPES,
        "predicted_opposite_stance_independent": predicted_type
        == "independent_conflict",
        "oracle_dependency_type": oracle_type,
        "oracle_dependency_score": oracle_score,
        "oracle_same_community": oracle.community_by_node[left.node_id]
        == oracle.community_by_node[right.node_id],
        "oracle_opposite_stance_independent": oracle_type == "independent_conflict",
    }


def dependency_estimator_metrics(records: List[dict]) -> List[dict]:
    return [
        _metric_row("all", records),
        _metric_row(
            "held_out_families",
            [
                record
                for record in records
                if record["perturbation_family"] in HELD_OUT_FAMILIES
            ],
        ),
    ]


def dependency_estimator_report(records: List[dict], metrics: List[dict]) -> str:
    by_group = {row["group"]: row for row in metrics}
    all_row = by_group.get("all", {})
    held_out_row = by_group.get("held_out_families", {})
    conflict_tracked = "independent_conflict_recall" in all_row
    oracle_gap = 1.0 - float(all_row.get("dependency_type_macro_f1", 0.0))
    lines = [
        "# Dependency Estimator Report",
        "",
        "Rule baseline exists: yes",
        "Trained learned model: no",
        "Held-out perturbation performance reported: "
        + ("yes" if int(held_out_row.get("pair_count", 0)) > 0 else "no"),
        "Conflict recall tracked: " + ("yes" if conflict_tracked else "no"),
        "Oracle gap reported: yes",
        "",
        "## Metrics",
        "",
        f"- Pair records: {len(records)}",
        f"- Dependency type macro-F1: {all_row.get('dependency_type_macro_f1', 0.0)}",
        f"- Dependency score MAE: {all_row.get('dependency_score_mae', 0.0)}",
        f"- Same-community F1: {all_row.get('same_community_f1', 0.0)}",
        f"- Independent-conflict recall: {all_row.get('independent_conflict_recall', 0.0)}",
        f"- Oracle gap proxy (1 - dependency type macro-F1): {oracle_gap}",
        "",
        "## Held-Out Perturbation Families",
        "",
        f"- Families: {', '.join(sorted(HELD_OUT_FAMILIES))}",
        f"- Pair count: {held_out_row.get('pair_count', 0)}",
        f"- Dependency type macro-F1: {held_out_row.get('dependency_type_macro_f1', 0.0)}",
        "",
        "This is a deterministic rule baseline, not a learned dependency estimator.",
        "It uses allowed text exactness, source/document metadata, parent/provenance links, node roles, and stance opposition.",
        "It does not use dataset identity or perturbation family as model input.",
        "",
    ]
    return "\n".join(lines)


def write_dependency_estimator_metrics_csv(path: str | Path, rows: List[dict]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "group",
        "pair_count",
        "dependency_type_macro_f1",
        "dependency_score_mae",
        "same_community_f1",
        "independent_conflict_recall",
        "oracle_gap_proxy",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _metric_row(group: str, records: List[dict]) -> dict:
    macro_f1 = _macro_f1(
        [str(record["oracle_dependency_type"]) for record in records],
        [str(record["predicted_dependency_type"]) for record in records],
    )
    same_community_f1 = _binary_f1(
        [bool(record["oracle_same_community"]) for record in records],
        [bool(record["predicted_same_community"]) for record in records],
    )
    conflict_recall = _positive_recall(
        [
            bool(record["oracle_opposite_stance_independent"])
            for record in records
        ],
        [
            bool(record["predicted_opposite_stance_independent"])
            for record in records
        ],
    )
    score_mae = _mean(
        abs(
            float(record["oracle_dependency_score"])
            - float(record["predicted_dependency_score"])
        )
        for record in records
    )
    return {
        "group": group,
        "pair_count": len(records),
        "dependency_type_macro_f1": macro_f1,
        "dependency_score_mae": score_mae,
        "same_community_f1": same_community_f1,
        "independent_conflict_recall": conflict_recall,
        "oracle_gap_proxy": 1.0 - macro_f1,
    }


def _predict_dependency_type(
    graph: GraphRecord, left: EvidenceNode, right: EvidenceNode
) -> str:
    edge_type = _provenance_edge_type(graph, left.node_id, right.node_id)
    if edge_type in DEPENDENCY_SCORES:
        return edge_type
    if _content_hash(left.content) == _content_hash(right.content):
        return "exact_duplicate"
    if (
        left.metadata.get("parent_node_id") == right.node_id
        or right.metadata.get("parent_node_id") == left.node_id
    ):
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
    if {left.stance_label, right.stance_label} == {"supports", "refutes"}:
        return "independent_conflict"
    return "independent"


def _input_features(graph: GraphRecord, left: EvidenceNode, right: EvidenceNode) -> dict:
    return {
        "left_node_type": left.node_type,
        "right_node_type": right.node_type,
        "same_source": bool(left.source_id and left.source_id == right.source_id),
        "same_document": bool(
            left.document_id and left.document_id == right.document_id
        ),
        "has_parent_link": (
            left.metadata.get("parent_node_id") == right.node_id
            or right.metadata.get("parent_node_id") == left.node_id
        ),
        "explicit_edge_type": _provenance_edge_type(graph, left.node_id, right.node_id)
        or "none",
        "content_hash_equal": _content_hash(left.content) == _content_hash(right.content),
        "opposite_support_refute_stance": {left.stance_label, right.stance_label}
        == {"supports", "refutes"},
    }


def _provenance_edge_type(graph: GraphRecord, left_id: str, right_id: str) -> str | None:
    for edge in graph.provenance_edges:
        if {edge.source, edge.target} == {left_id, right_id}:
            return edge.edge_type
    return None


def _macro_f1(gold: List[str], predicted: List[str]) -> float:
    labels = sorted(set(gold) | set(predicted))
    if not labels:
        return 0.0
    return _mean(_label_f1(gold, predicted, label) for label in labels)


def _label_f1(gold: List[str], predicted: List[str], label: str) -> float:
    tp = sum(1 for g, p in zip(gold, predicted) if g == label and p == label)
    fp = sum(1 for g, p in zip(gold, predicted) if g != label and p == label)
    fn = sum(1 for g, p in zip(gold, predicted) if g == label and p != label)
    if tp == 0 and fp == 0 and fn == 0:
        return 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    if precision + recall == 0.0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def _binary_f1(gold: List[bool], predicted: List[bool]) -> float:
    tp = sum(1 for g, p in zip(gold, predicted) if g and p)
    fp = sum(1 for g, p in zip(gold, predicted) if not g and p)
    fn = sum(1 for g, p in zip(gold, predicted) if g and not p)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    if precision + recall == 0.0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def _positive_recall(gold: List[bool], predicted: List[bool]) -> float:
    positives = sum(1 for value in gold if value)
    if positives == 0:
        return 0.0
    true_positives = sum(1 for g, p in zip(gold, predicted) if g and p)
    return true_positives / positives


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    if not values:
        return 0.0
    return sum(values) / len(values)


def _content_hash(text: str) -> str:
    return sha256(" ".join(text.lower().split()).encode("utf-8")).hexdigest()
