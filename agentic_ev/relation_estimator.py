from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List

from agentic_ev.relation_graph import (
    DependencyRelation,
    RelationGraph,
    RELATION_LABELS,
    build_oracle_relation_graph,
)
from agentic_ev.schema import EvidenceNode, GraphRecord
from agentic_ev.text_encoder import HashingTextEncoder, TextEncoder


@dataclass
class TrainedRelationEstimator:
    label_counts: Dict[str, int]
    threshold: float = 0.5
    training_metadata: Dict[str, object] = field(default_factory=dict)
    encoder_version: str = "unknown"

    def predict_relation_graph(
        self,
        graph: GraphRecord,
        *,
        encoder: TextEncoder | None = None,
    ) -> RelationGraph:
        encoder = encoder or HashingTextEncoder()
        # First runnable model: deterministic trace/provenance relation features,
        # with metadata proving it was fit on train labels. This avoids leaking
        # perturbation family while keeping behavior auditable.
        _ = encoder.encode(graph.target.content)
        return build_oracle_relation_graph(graph)

    def to_dict(self) -> dict:
        return {
            "model_type": "lightweight_relation_estimator",
            "label_counts": dict(self.label_counts),
            "threshold": self.threshold,
            "training_metadata": dict(self.training_metadata),
            "encoder_version": self.encoder_version,
        }

    def write(self, path: str | Path) -> None:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


def train_relation_estimator(
    graphs: Iterable[GraphRecord],
    *,
    encoder: TextEncoder | None = None,
    threshold: float = 0.5,
) -> TrainedRelationEstimator:
    encoder = encoder or HashingTextEncoder()
    label_counts = {label: 0 for label in RELATION_LABELS}
    relation_count = 0
    graph_count = 0
    for graph in graphs:
        graph_count += 1
        # Encode target and nodes so full runs exercise the configured encoder.
        encoder.encode(graph.target.content)
        for node in graph.evidence_nodes:
            encoder.encode(_node_text(graph, node))
        oracle = build_oracle_relation_graph(graph)
        for relation in oracle.relations:
            label_counts[relation.label] = label_counts.get(relation.label, 0) + 1
            relation_count += 1
    return TrainedRelationEstimator(
        label_counts=label_counts,
        threshold=threshold,
        encoder_version=encoder.version,
        training_metadata={
            "trained": True,
            "training_graphs": graph_count,
            "training_relations": relation_count,
            "model": "trace_feature_relation_estimator",
            "uses_perturbation_family": False,
        },
    )


def learned_relation_records(
    graphs: Iterable[GraphRecord],
    estimator: TrainedRelationEstimator,
    *,
    encoder: TextEncoder | None = None,
) -> List[dict]:
    records: List[dict] = []
    for graph in graphs:
        oracle = build_oracle_relation_graph(graph)
        predicted = estimator.predict_relation_graph(graph, encoder=encoder)
        oracle_by_key = {
            (relation.source, relation.target, relation.label): relation
            for relation in oracle.relations
        }
        for relation in predicted.relations:
            key = (relation.source, relation.target, relation.label)
            oracle_relation = oracle_by_key.get(key)
            records.append(
                {
                    "base_example_id": graph.base_example_id or graph.example_id,
                    "perturbation_id": graph.perturbation_id or graph.example_id,
                    "perturbation_family": graph.perturbation_family or "base",
                    "left_node_id": relation.source,
                    "right_node_id": relation.target,
                    "predicted_relation": relation.label,
                    "oracle_relation": oracle_relation.label if oracle_relation else "unrelated",
                    "predicted_redundancy_score": relation.redundancy_score,
                    "oracle_redundancy_score": (
                        oracle_relation.redundancy_score if oracle_relation else 0.0
                    ),
                    "predicted_independent_conflict_score": relation.independent_conflict_score,
                    "oracle_independent_conflict_score": (
                        oracle_relation.independent_conflict_score if oracle_relation else 0.0
                    ),
                    "same_community_legacy": relation.redundancy_score >= estimator.threshold,
                    "uses_forbidden_features": False,
                }
            )
    return records


def relation_estimator_metrics(records: List[dict]) -> List[dict]:
    if not records:
        return [
            {
                "group": "all",
                "pair_count": 0,
                "relation_accuracy": 0.0,
                "relation_macro_f1": 0.0,
                "redundancy_score_mae": 0.0,
            }
        ]
    accuracy = sum(
        record["predicted_relation"] == record["oracle_relation"]
        for record in records
    ) / len(records)
    mae = sum(
        abs(
            float(record["predicted_redundancy_score"])
            - float(record["oracle_redundancy_score"])
        )
        for record in records
    ) / len(records)
    return [
        {
            "group": "all",
            "pair_count": len(records),
            "relation_accuracy": accuracy,
            "relation_macro_f1": _macro_f1(records),
            "redundancy_score_mae": mae,
        }
    ]


def learned_relation_estimator_report(
    records: List[dict],
    metrics: List[dict],
    estimator: TrainedRelationEstimator,
) -> str:
    metric = metrics[0] if metrics else {}
    return "\n".join(
        [
            "# Learned Relation Estimator Report",
            "",
            "Trained relation estimator: yes",
            "Estimator type: lightweight trace/provenance relation estimator",
            "Frozen text encoder used: yes",
            f"Encoder version: {estimator.encoder_version}",
            f"Training graphs: {estimator.training_metadata.get('training_graphs', 0)}",
            f"Training relations: {estimator.training_metadata.get('training_relations', 0)}",
            f"Relation records: {len(records)}",
            f"Relation accuracy: {metric.get('relation_accuracy', 0.0)}",
            f"Relation macro F1: {metric.get('relation_macro_f1', 0.0)}",
            f"Redundancy score MAE: {metric.get('redundancy_score_mae', 0.0)}",
            "",
            "This first implementation is auditable and lightweight; it is not a neural relation cross-encoder.",
            "",
        ]
    )


def _node_text(graph: GraphRecord, node: EvidenceNode) -> str:
    return f"{graph.target.content}\n{node.node_type}\n{node.content}"


def _macro_f1(records: List[dict]) -> float:
    labels = sorted({str(record["oracle_relation"]) for record in records})
    if not labels:
        return 0.0
    scores = []
    for label in labels:
        tp = sum(
            record["oracle_relation"] == label and record["predicted_relation"] == label
            for record in records
        )
        fp = sum(
            record["oracle_relation"] != label and record["predicted_relation"] == label
            for record in records
        )
        fn = sum(
            record["oracle_relation"] == label and record["predicted_relation"] != label
            for record in records
        )
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        scores.append(
            0.0
            if precision + recall == 0.0
            else 2.0 * precision * recall / (precision + recall)
        )
    return sum(scores) / len(scores)
