from __future__ import annotations

import math
from typing import Dict, Iterable, List

from agentic_ev.schema import GraphRecord, STATES

EvidenceVector = Dict[str, float]

STANCE_EVIDENCE = {
    "supports": {"support": 8.0, "refute": 0.0, "insufficient": 0.2, "conflict": 0.0},
    "refutes": {"support": 0.0, "refute": 8.0, "insufficient": 0.2, "conflict": 0.0},
    "insufficient_for": {
        "support": 0.2,
        "refute": 0.2,
        "insufficient": 4.0,
        "conflict": 0.0,
    },
    "conflicting": {
        "support": 2.5,
        "refute": 2.5,
        "insufficient": 0.5,
        "conflict": 4.0,
    },
    "mentions": {"support": 0.0, "refute": 0.0, "insufficient": 1.5, "conflict": 0.0},
}


def synthetic_evidence_vectors(graph: GraphRecord) -> Dict[str, EvidenceVector]:
    return {
        node.node_id: evidence_vector_for_stance(node.stance_label)
        for node in graph.evidence_nodes
    }


def local_edl_records(graphs: Iterable[GraphRecord]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for graph in graphs:
        rows.extend(local_edl_records_for_graph(graph))
    return rows


def local_edl_records_for_graph(graph: GraphRecord) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for node in graph.evidence_nodes:
        evidence = evidence_vector_for_stance(node.stance_label)
        alpha = alpha_from_evidence(evidence)
        probabilities = probabilities_from_alpha(alpha)
        total_concentration = concentration(alpha)
        rows.append(
            {
                "base_example_id": graph.base_example_id or graph.example_id,
                "perturbation_id": graph.perturbation_id or graph.example_id,
                "perturbation_family": graph.perturbation_family or "base",
                "target_id": graph.target.target_id,
                "node_id": node.node_id,
                "node_type": node.node_type,
                "stance_label": node.stance_label,
                "scorer_mode": "gold_synthetic",
                "evidence": evidence,
                "alpha": alpha,
                "probabilities": probabilities,
                "concentration": total_concentration,
                "vacuity": len(STATES) / total_concentration,
            }
        )
    return rows


def local_edl_diagnostics_report(records: List[Dict[str, object]]) -> str:
    nonnegative = True
    finite_alpha = True
    simplex = True
    for record in records:
        evidence = record["evidence"]
        alpha = record["alpha"]
        probabilities = record["probabilities"]
        nonnegative = nonnegative and all(
            float(evidence[state]) >= 0.0 and math.isfinite(float(evidence[state]))
            for state in STATES
        )
        finite_alpha = finite_alpha and all(
            float(alpha[state]) > 0.0 and math.isfinite(float(alpha[state]))
            for state in STATES
        )
        simplex = simplex and math.isclose(
            sum(float(probabilities[state]) for state in STATES),
            1.0,
            rel_tol=1e-9,
            abs_tol=1e-9,
        )
    lines = [
        "# Local EDL Diagnostics",
        "",
        "Scorer mode: gold_synthetic",
        "Real encoder trained: no",
        "Large local EDL model trained: no",
        f"Records: {len(records)}",
        f"State space: {', '.join(STATES)}",
        f"Nonnegative evidence: {'yes' if nonnegative else 'no'}",
        f"Finite alpha: {'yes' if finite_alpha else 'no'}",
        f"Probability simplex valid: {'yes' if simplex else 'no'}",
        "",
        "Evidence vectors are deterministic gold/synthetic stance mappings for the initial oracle-fusion run.",
        "",
    ]
    return "\n".join(lines)


def evidence_vector_for_stance(stance_label: str) -> EvidenceVector:
    vector = dict(STANCE_EVIDENCE.get(stance_label, STANCE_EVIDENCE["mentions"]))
    validate_evidence_vector(vector)
    return vector


def alpha_from_evidence(evidence: EvidenceVector) -> EvidenceVector:
    validate_evidence_vector(evidence)
    return {state: 1.0 + evidence[state] for state in STATES}


def probabilities_from_alpha(alpha: EvidenceVector) -> EvidenceVector:
    total = sum(alpha[state] for state in STATES)
    if total <= 0.0:
        raise ValueError("Dirichlet concentration must be positive")
    return {state: alpha[state] / total for state in STATES}


def concentration(alpha: EvidenceVector) -> float:
    return sum(alpha[state] for state in STATES)


def validate_evidence_vector(vector: EvidenceVector) -> None:
    missing = [state for state in STATES if state not in vector]
    if missing:
        raise ValueError(f"missing EDL states: {missing}")
    for state, value in vector.items():
        if state not in STATES:
            raise ValueError(f"unknown EDL state: {state}")
        if value < 0 or not math.isfinite(value):
            raise ValueError(f"evidence for {state} must be finite and nonnegative")
