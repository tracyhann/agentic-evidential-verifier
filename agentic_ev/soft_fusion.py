from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List

from agentic_ev.edl import EvidenceVector, alpha_from_evidence, probabilities_from_alpha
from agentic_ev.fusion import FusionResult
from agentic_ev.relation_graph import RelationGraph
from agentic_ev.schema import GraphRecord, STATES


@dataclass(frozen=True)
class SoftNodeWeight:
    node_id: str
    coverage: float
    novelty: float
    quality: float
    corrected_evidence: EvidenceVector
    parent_relations: List[dict]

    def to_dict(self) -> dict:
        return {
            "node_id": self.node_id,
            "coverage": self.coverage,
            "novelty": self.novelty,
            "quality": self.quality,
            "corrected_evidence": dict(self.corrected_evidence),
            "parent_relations": list(self.parent_relations),
        }


@dataclass(frozen=True)
class SoftFusionOutput:
    result: FusionResult
    node_weights: List[SoftNodeWeight]


def soft_relation_graph_fuse(
    graph: GraphRecord,
    evidence_vectors: Dict[str, EvidenceVector],
    relation_graph: RelationGraph,
    *,
    method: str,
    conflict_lambda: float = 0.75,
) -> FusionResult:
    return soft_relation_graph_fusion_output(
        graph,
        evidence_vectors,
        relation_graph,
        method=method,
        conflict_lambda=conflict_lambda,
    ).result


def soft_relation_graph_fusion_output(
    graph: GraphRecord,
    evidence_vectors: Dict[str, EvidenceVector],
    relation_graph: RelationGraph,
    *,
    method: str,
    conflict_lambda: float = 0.75,
) -> SoftFusionOutput:
    node_weights: List[SoftNodeWeight] = []
    total = {state: 0.0 for state in STATES}
    corrected_by_node: Dict[str, EvidenceVector] = {}
    for node in graph.evidence_nodes:
        parents = relation_graph.parents_by_child(node.node_id)
        coverage = _coverage([relation.redundancy_score for relation in parents])
        novelty = max(0.0, min(1.0, 1.0 - coverage))
        quality = _quality(node.metadata)
        raw = evidence_vectors[node.node_id]
        corrected = {
            state: novelty * quality * raw[state]
            for state in STATES
        }
        corrected_by_node[node.node_id] = corrected
        for state in STATES:
            total[state] += corrected[state]
        node_weights.append(
            SoftNodeWeight(
                node_id=node.node_id,
                coverage=coverage,
                novelty=novelty,
                quality=quality,
                corrected_evidence=corrected,
                parent_relations=[relation.to_dict() for relation in parents],
            )
        )

    has_conflict = relation_graph.has_independent_conflict
    if has_conflict:
        total["conflict"] += _conflict_bonus(
            corrected_by_node,
            relation_graph,
            conflict_lambda=conflict_lambda,
        )

    alpha = alpha_from_evidence(total)
    concentration = sum(alpha[state] for state in STATES)
    probabilities = probabilities_from_alpha(alpha)
    return SoftFusionOutput(
        result=FusionResult(
            method=method,
            alpha=alpha,
            probabilities=probabilities,
            concentration=concentration,
            vacuity=len(STATES) / concentration,
            effective_independent_count=_effective_count(node_weights),
            has_independent_conflict=has_conflict,
        ),
        node_weights=node_weights,
    )


def soft_fusion_node_weight_records(
    graphs: Iterable[GraphRecord],
    outputs_by_graph_method: Dict[tuple[str, str], SoftFusionOutput],
) -> List[dict]:
    rows: List[dict] = []
    for graph in graphs:
        graph_key = graph.perturbation_id or graph.example_id
        for (perturbation_id, method), output in outputs_by_graph_method.items():
            if perturbation_id != graph_key:
                continue
            for weight in output.node_weights:
                rows.append(
                    {
                        "base_example_id": graph.base_example_id or graph.example_id,
                        "perturbation_id": graph_key,
                        "perturbation_family": graph.perturbation_family or "base",
                        "method": method,
                        **weight.to_dict(),
                    }
                )
    return rows


def _coverage(scores: List[float]) -> float:
    residual = 1.0
    for score in scores:
        residual *= 1.0 - max(0.0, min(1.0, score))
    return 1.0 - residual


def _quality(metadata: dict) -> float:
    value = metadata.get("quality")
    if value is None:
        return 1.0
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 1.0


def _conflict_bonus(
    corrected_by_node: Dict[str, EvidenceVector],
    relation_graph: RelationGraph,
    *,
    conflict_lambda: float,
) -> float:
    bonus = 0.0
    for relation in relation_graph.relations:
        if relation.independent_conflict_score <= 0.0:
            continue
        left = corrected_by_node.get(relation.source)
        right = corrected_by_node.get(relation.target)
        if not left or not right:
            continue
        support_mass = max(left["support"], right["support"])
        refute_mass = max(left["refute"], right["refute"])
        bonus += (
            conflict_lambda
            * relation.independent_conflict_score
            * min(support_mass, refute_mass)
        )
    return bonus


def _effective_count(weights: List[SoftNodeWeight]) -> int:
    return sum(1 for weight in weights if weight.novelty * weight.quality > 1e-9)
