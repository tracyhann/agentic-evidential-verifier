from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from agentic_ev.edl import (
    EvidenceVector,
    alpha_from_evidence,
    concentration,
    probabilities_from_alpha,
    validate_evidence_vector,
)
from agentic_ev.schema import EvidenceNode, GraphRecord, STATES


@dataclass
class TrainedEDLScorer:
    weights: List[List[float]]
    feature_dim: int
    evidence_strength: float = 10.0
    training_metadata: Dict[str, object] = field(default_factory=dict)

    @classmethod
    def state_for_stance(cls, stance_label: str) -> str:
        return {
            "supports": "support",
            "refutes": "refute",
            "insufficient_for": "insufficient",
            "conflicting": "conflict",
            "mentions": "insufficient",
        }.get(stance_label, "insufficient")

    def predict_probabilities(
        self, graph: GraphRecord, node: EvidenceNode
    ) -> Dict[str, float]:
        features = _node_features(graph, node, self.feature_dim)
        logits = [
            sum(self.weights[class_index][index] * value for index, value in features)
            for class_index in range(len(STATES))
        ]
        return _softmax(logits)

    def evidence_vector(self, graph: GraphRecord, node: EvidenceNode) -> EvidenceVector:
        probabilities = self.predict_probabilities(graph, node)
        evidence = {
            state: max(0.0, self.evidence_strength * probabilities[state])
            for state in STATES
        }
        validate_evidence_vector(evidence)
        return evidence

    def evidence_vectors(self, graph: GraphRecord) -> Dict[str, EvidenceVector]:
        return {
            node.node_id: self.evidence_vector(graph, node)
            for node in graph.evidence_nodes
        }

    def local_edl_records(self, graphs: Iterable[GraphRecord]) -> List[dict]:
        rows: List[dict] = []
        for graph in graphs:
            for node in graph.evidence_nodes:
                evidence = self.evidence_vector(graph, node)
                alpha = alpha_from_evidence(evidence)
                rows.append(
                    {
                        "base_example_id": graph.base_example_id or graph.example_id,
                        "perturbation_id": graph.perturbation_id or graph.example_id,
                        "perturbation_family": graph.perturbation_family or "base",
                        "target_id": graph.target.target_id,
                        "node_id": node.node_id,
                        "node_type": node.node_type,
                        "stance_label": node.stance_label,
                        "scorer_mode": "trained_lightweight",
                        "evidence": evidence,
                        "alpha": alpha,
                        "probabilities": probabilities_from_alpha(alpha),
                        "concentration": concentration(alpha),
                        "vacuity": len(STATES) / concentration(alpha),
                    }
                )
        return rows

    def to_dict(self) -> dict:
        return {
            "model_type": "hashed_softmax_edl",
            "states": list(STATES),
            "feature_dim": self.feature_dim,
            "evidence_strength": self.evidence_strength,
            "weights": self.weights,
            "training_metadata": dict(self.training_metadata),
        }

    def write(self, path: str | Path) -> None:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


def train_edl_scorer(
    graphs: Iterable[GraphRecord],
    *,
    epochs: int = 30,
    learning_rate: float = 0.25,
    feature_dim: int = 512,
    evidence_strength: float = 10.0,
    l2: float = 0.0001,
) -> TrainedEDLScorer:
    examples = [
        (graph, node, STATES.index(TrainedEDLScorer.state_for_stance(node.stance_label)))
        for graph in graphs
        for node in graph.evidence_nodes
    ]
    if not examples:
        raise ValueError("cannot train EDL scorer without evidence nodes")

    weights = [[0.0 for _ in range(feature_dim)] for _ in STATES]
    for _epoch in range(max(1, epochs)):
        for graph, node, gold_index in examples:
            features = _node_features(graph, node, feature_dim)
            logits = [
                sum(weights[class_index][index] * value for index, value in features)
                for class_index in range(len(STATES))
            ]
            probabilities = _softmax_list(logits)
            for class_index in range(len(STATES)):
                error = probabilities[class_index] - (
                    1.0 if class_index == gold_index else 0.0
                )
                for index, value in features:
                    weights[class_index][index] -= learning_rate * (
                        error * value + l2 * weights[class_index][index]
                    )

    scorer = TrainedEDLScorer(
        weights=weights,
        feature_dim=feature_dim,
        evidence_strength=evidence_strength,
        training_metadata={
            "trained": True,
            "training_examples": len(examples),
            "epochs": epochs,
            "learning_rate": learning_rate,
            "feature_dim": feature_dim,
            "model": "hashed_softmax",
        },
    )
    return scorer


def trained_edl_diagnostics_report(records: List[dict], scorer: TrainedEDLScorer) -> str:
    rows = list(records)
    nonnegative = all(
        all(float(row["evidence"][state]) >= 0.0 for state in STATES) for row in rows
    )
    simplex = all(
        math.isclose(
            sum(float(row["probabilities"][state]) for state in STATES),
            1.0,
            rel_tol=1e-9,
            abs_tol=1e-9,
        )
        for row in rows
    )
    return "\n".join(
        [
            "# Trained Local EDL Diagnostics",
            "",
            "Scorer mode: trained_lightweight",
            "Real encoder trained: no",
            "Lightweight EDL head trained: yes",
            f"Training examples: {scorer.training_metadata.get('training_examples', 0)}",
            f"Epochs: {scorer.training_metadata.get('epochs', 0)}",
            f"Feature dim: {scorer.feature_dim}",
            f"Records: {len(rows)}",
            f"Nonnegative evidence: {'yes' if nonnegative else 'no'}",
            f"Probability simplex valid: {'yes' if simplex else 'no'}",
            "",
            "The scorer is a hashed bag-of-words softmax head trained from local dataset labels.",
            "It does not download or fine-tune a large pretrained encoder.",
            "",
        ]
    )


def _node_features(
    graph: GraphRecord, node: EvidenceNode, feature_dim: int
) -> List[Tuple[int, float]]:
    counts: Dict[int, float] = {0: 1.0}
    target_tokens = _tokens(graph.target.content)
    node_tokens = _tokens(node.content)
    for token in target_tokens:
        _add(counts, feature_dim, "target", token, 0.7)
    for token in node_tokens:
        _add(counts, feature_dim, "evidence", token, 1.0)
    for token in sorted(set(target_tokens) & set(node_tokens)):
        _add(counts, feature_dim, "overlap", token, 1.2)
    _add(counts, feature_dim, "node_type", node.node_type, 0.5)
    if node.source_id:
        _add(counts, feature_dim, "source_present", "yes", 0.2)
    norm = math.sqrt(sum(value * value for value in counts.values())) or 1.0
    return sorted((index, value / norm) for index, value in counts.items())


def _add(
    counts: Dict[int, float],
    feature_dim: int,
    namespace: str,
    value: str,
    amount: float,
) -> None:
    index = _hash_index(f"{namespace}:{value}", feature_dim)
    counts[index] = counts.get(index, 0.0) + amount


def _tokens(text: str) -> List[str]:
    cleaned = []
    for char in text.lower():
        cleaned.append(char if char.isalnum() else " ")
    return [token for token in "".join(cleaned).split() if token]


def _hash_index(value: str, feature_dim: int) -> int:
    if feature_dim < 2:
        raise ValueError("feature_dim must be at least 2")
    digest = sha256(value.encode("utf-8")).hexdigest()
    return 1 + (int(digest[:12], 16) % (feature_dim - 1))


def _softmax(logits: List[float]) -> Dict[str, float]:
    values = _softmax_list(logits)
    return {state: values[index] for index, state in enumerate(STATES)}


def _softmax_list(logits: List[float]) -> List[float]:
    max_logit = max(logits)
    exps = [math.exp(logit - max_logit) for logit in logits]
    total = sum(exps)
    return [value / total for value in exps]
