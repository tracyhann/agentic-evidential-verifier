from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Callable, Dict, Iterable, List, Sequence

from agentic_ev.edl import (
    EvidenceVector,
    alpha_from_evidence,
    probabilities_from_alpha,
    synthetic_evidence_vectors,
)
from agentic_ev.oracle import build_oracle_dependencies
from agentic_ev.schema import EvidenceNode, GraphRecord, STATES

FUSION_METHODS = (
    "naive_edl_sum",
    "source_dedup",
    "semantic_dedup",
    "provenance_only",
    "oracle_provenance_corrected_edl",
)
LEARNED_FUSION_METHOD = "learned_provenance_corrected_edl"
REAL_FUSION_METHODS = FUSION_METHODS + (LEARNED_FUSION_METHOD,)


@dataclass(frozen=True)
class FusionResult:
    method: str
    alpha: EvidenceVector
    probabilities: EvidenceVector
    concentration: float
    vacuity: float
    effective_independent_count: int
    has_independent_conflict: bool


def fuse_graph(
    graph: GraphRecord,
    evidence_vectors: Dict[str, EvidenceVector],
    *,
    method: str,
    dependency_communities: Sequence[Sequence[str]] | None = None,
    effective_independent_count: int | None = None,
    has_independent_conflict: bool | None = None,
) -> FusionResult:
    if method not in REAL_FUSION_METHODS:
        raise ValueError(f"unknown fusion method: {method}")
    if method == "naive_edl_sum":
        evidence = _sum_vectors(evidence_vectors.values())
        return _result(method, evidence, len(graph.evidence_nodes), False)
    if method == "source_dedup":
        groups = _source_groups(graph.evidence_nodes)
        evidence = _sum_vectors(
            _pool_group(group, evidence_vectors) for group in groups
        )
        return _result(method, evidence, len(groups), False)
    if method == "semantic_dedup":
        groups = _semantic_groups(graph.evidence_nodes)
        evidence = _sum_vectors(_pool_group(group, evidence_vectors) for group in groups)
        return _result(method, evidence, len(groups), False)
    if method == "provenance_only":
        groups = _provenance_groups(graph)
        evidence = _sum_vectors(_pool_group(group, evidence_vectors) for group in groups)
        return _result(method, evidence, len(groups), False)

    if method == "oracle_provenance_corrected_edl":
        oracle = build_oracle_dependencies(graph)
        return _community_fusion_result(
            graph,
            evidence_vectors,
            method=method,
            communities=oracle.communities,
            effective_independent_count=oracle.effective_independent_count,
            has_independent_conflict=oracle.has_independent_conflict,
        )

    if dependency_communities is None or effective_independent_count is None:
        raise ValueError("learned fusion requires dependency communities")
    return _community_fusion_result(
        graph,
        evidence_vectors,
        method=method,
        communities=dependency_communities,
        effective_independent_count=effective_independent_count,
        has_independent_conflict=bool(has_independent_conflict),
    )


def fusion_records(
    graphs: Iterable[GraphRecord],
    methods: Sequence[str] = FUSION_METHODS,
    evidence_provider: Callable[[GraphRecord], Dict[str, EvidenceVector]] = synthetic_evidence_vectors,
    learned_dependency_provider: Callable[[GraphRecord], object] | None = None,
) -> List[dict]:
    records: List[dict] = []
    for graph in graphs:
        evidence_vectors = evidence_provider(graph)
        by_method = {}
        for method in methods:
            if method == LEARNED_FUSION_METHOD:
                if learned_dependency_provider is None:
                    raise ValueError("learned fusion records require a dependency provider")
                dependency = learned_dependency_provider(graph)
                by_method[method] = fuse_graph(
                    graph,
                    evidence_vectors,
                    method=method,
                    dependency_communities=dependency.communities,
                    effective_independent_count=dependency.effective_independent_count,
                    has_independent_conflict=dependency.has_independent_conflict,
                )
            else:
                by_method[method] = fuse_graph(graph, evidence_vectors, method=method)
        naive_concentration = by_method["naive_edl_sum"].concentration
        for method, result in by_method.items():
            probabilities = dict(result.probabilities)
            records.append(
                {
                    "base_example_id": graph.base_example_id or graph.example_id,
                    "perturbation_id": graph.perturbation_id or graph.example_id,
                    "perturbation_family": graph.perturbation_family or "base",
                    "method": method,
                    "alpha": dict(result.alpha),
                    "probabilities": probabilities,
                    "concentration": result.concentration,
                    "vacuity": result.vacuity,
                    "inflation_gap_vs_naive": naive_concentration
                    - result.concentration,
                    "support_probability": probabilities["support"],
                    "refute_probability": probabilities["refute"],
                    "conflict_probability": probabilities["conflict"],
                    "effective_independent_count": result.effective_independent_count,
                    "has_independent_conflict": result.has_independent_conflict,
                }
            )
    return records


def fusion_report(records: List[dict]) -> str:
    duplicate_flat = _duplicate_x10_corrected_flat(records)
    naive_rises = _naive_duplicate_rises(records)
    independent_support_rises = _independent_support_rises(records)
    independent_refute_retained = _independent_refute_retained(records)
    rare_refute_retained = _rare_refute_retained(records)
    lines = [
        "# Provenance Fusion Report",
        "",
        f"Fusion records: {len(records)}",
        f"Methods: {', '.join(sorted({str(row['method']) for row in records}))}",
        "",
        f"Duplicate x10 corrected concentration flat: {'yes' if duplicate_flat else 'no'}",
        f"Naive duplicate concentration rises: {'yes' if naive_rises else 'no'}",
        f"Independent support increases corrected concentration: {'yes' if independent_support_rises else 'no'}",
        f"Independent refute/conflict retained: {'yes' if independent_refute_retained else 'no'}",
        f"Rare refute retained against duplicate support: {'yes' if rare_refute_retained else 'no'}",
        "",
        "Fusion outputs use the supplied local EDL vectors.",
        "Oracle fusion remains an upper-bound method; learned fusion uses supplied dependency communities.",
        "",
    ]
    return "\n".join(lines)


def _community_fusion_result(
    graph: GraphRecord,
    evidence_vectors: Dict[str, EvidenceVector],
    *,
    method: str,
    communities: Sequence[Sequence[str]],
    effective_independent_count: int,
    has_independent_conflict: bool,
) -> FusionResult:
    communities_as_nodes = [
        [node for node in graph.evidence_nodes if node.node_id in set(community)]
        for community in communities
    ]
    pooled = [_pool_group(group, evidence_vectors) for group in communities_as_nodes]
    evidence = _sum_vectors(pooled)
    conflict = has_independent_conflict or _pooled_support_refute_conflict(pooled)
    if conflict:
        support_mass = sum(vector["support"] for vector in pooled)
        refute_mass = sum(vector["refute"] for vector in pooled)
        evidence["conflict"] += 0.75 * min(support_mass, refute_mass)
    return _result(method, evidence, effective_independent_count, conflict)


def _pooled_support_refute_conflict(pooled: List[EvidenceVector]) -> bool:
    has_support = any(vector["support"] > vector["refute"] for vector in pooled)
    has_refute = any(vector["refute"] > vector["support"] for vector in pooled)
    return has_support and has_refute


def _result(
    method: str,
    evidence: EvidenceVector,
    effective_count: int,
    has_conflict: bool,
) -> FusionResult:
    alpha = alpha_from_evidence(evidence)
    concentration = sum(alpha[state] for state in STATES)
    probabilities = probabilities_from_alpha(alpha)
    return FusionResult(
        method=method,
        alpha=alpha,
        probabilities=probabilities,
        concentration=concentration,
        vacuity=len(STATES) / concentration,
        effective_independent_count=effective_count,
        has_independent_conflict=has_conflict,
    )


def _rows_by_key(records: List[dict], method: str, family: str) -> Dict[str, dict]:
    return {
        str(row["base_example_id"]): row
        for row in records
        if row["method"] == method and row["perturbation_family"] == family
    }


def _duplicate_x10_corrected_flat(records: List[dict], tolerance: float = 1e-9) -> bool:
    clean = _rows_by_key(records, "oracle_provenance_corrected_edl", "clean_single")
    duplicate = _rows_by_key(records, "oracle_provenance_corrected_edl", "duplicate_x10")
    if not clean or not duplicate:
        return False
    return all(
        abs(float(duplicate[base_id]["concentration"]) - float(clean[base_id]["concentration"]))
        <= tolerance
        for base_id in clean.keys() & duplicate.keys()
    )


def _naive_duplicate_rises(records: List[dict]) -> bool:
    clean = _rows_by_key(records, "naive_edl_sum", "clean_single")
    duplicate = _rows_by_key(records, "naive_edl_sum", "duplicate_x10")
    if not clean or not duplicate:
        return False
    return all(
        float(duplicate[base_id]["concentration"]) > float(clean[base_id]["concentration"])
        for base_id in clean.keys() & duplicate.keys()
    )


def _independent_support_rises(records: List[dict]) -> bool:
    clean = _rows_by_key(records, "oracle_provenance_corrected_edl", "clean_single")
    independent = _rows_by_key(
        records, "oracle_provenance_corrected_edl", "independent_support"
    )
    if not clean or not independent:
        return False
    return all(
        float(independent[base_id]["concentration"]) > float(clean[base_id]["concentration"])
        for base_id in clean.keys() & independent.keys()
    )


def _independent_refute_retained(records: List[dict]) -> bool:
    clean = _rows_by_key(records, "oracle_provenance_corrected_edl", "clean_single")
    refute = _rows_by_key(records, "oracle_provenance_corrected_edl", "independent_refute")
    if not clean or not refute:
        return False
    retained = []
    for base_id in clean.keys() & refute.keys():
        clean_signal = float(clean[base_id]["refute_probability"]) + float(
            clean[base_id]["conflict_probability"]
        )
        refute_signal = float(refute[base_id]["refute_probability"]) + float(
            refute[base_id]["conflict_probability"]
        )
        retained.append(refute_signal >= clean_signal)
    return bool(retained) and all(retained)


def _rare_refute_retained(records: List[dict]) -> bool:
    naive_rows = _rows_by_key(
        records, "naive_edl_sum", "duplicate_support_plus_rare_refute"
    )
    oracle_rows = _rows_by_key(
        records,
        "oracle_provenance_corrected_edl",
        "duplicate_support_plus_rare_refute",
    )
    if not naive_rows or not oracle_rows:
        return False
    comparisons = []
    for base_id in naive_rows.keys() & oracle_rows.keys():
        naive_signal = float(naive_rows[base_id]["refute_probability"]) + float(
            naive_rows[base_id]["conflict_probability"]
        )
        oracle_signal = float(oracle_rows[base_id]["refute_probability"]) + float(
            oracle_rows[base_id]["conflict_probability"]
        )
        comparisons.append(oracle_signal > naive_signal)
    return bool(comparisons) and all(comparisons)


def _sum_vectors(vectors: Iterable[EvidenceVector]) -> EvidenceVector:
    total = {state: 0.0 for state in STATES}
    for vector in vectors:
        for state in STATES:
            total[state] += vector[state]
    return total


def _pool_group(
    nodes: List[EvidenceNode], evidence_vectors: Dict[str, EvidenceVector]
) -> EvidenceVector:
    pooled = {state: 0.0 for state in STATES}
    for node in nodes:
        vector = evidence_vectors[node.node_id]
        for state in STATES:
            pooled[state] = max(pooled[state], vector[state])
    return pooled


def _source_groups(nodes: List[EvidenceNode]) -> List[List[EvidenceNode]]:
    groups: Dict[tuple, List[EvidenceNode]] = {}
    for node in nodes:
        key = (node.source_id or node.node_id, node.document_id or node.node_id)
        groups.setdefault(key, []).append(node)
    return list(groups.values())


def _semantic_groups(nodes: List[EvidenceNode], threshold: float = 0.72) -> List[List[EvidenceNode]]:
    groups: List[List[EvidenceNode]] = []
    for node in nodes:
        for group in groups:
            if any(_similarity(node.content, other.content) >= threshold for other in group):
                group.append(node)
                break
        else:
            groups.append([node])
    return groups


def _provenance_groups(graph: GraphRecord) -> List[List[EvidenceNode]]:
    oracle = build_oracle_dependencies(graph)
    return [
        [node for node in graph.evidence_nodes if node.node_id in set(group)]
        for group in oracle.communities
    ]


def _similarity(left: str, right: str) -> float:
    return SequenceMatcher(None, _normalize(left), _normalize(right)).ratio()


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())
