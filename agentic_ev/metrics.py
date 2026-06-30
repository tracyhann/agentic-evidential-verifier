from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Sequence

from agentic_ev.edl import EvidenceVector, synthetic_evidence_vectors
from agentic_ev.fusion import FUSION_METHODS, LEARNED_FUSION_METHOD, fuse_graph
from agentic_ev.oracle import build_oracle_dependencies
from agentic_ev.schema import GraphRecord, STATES

DUPLICATE_FAMILIES = {
    "clean_single",
    "duplicate_x2",
    "duplicate_x5",
    "duplicate_x10",
    "clean_trace",
    "duplicate_tool_result_x2",
    "duplicate_tool_result_x5",
    "duplicate_tool_result_x10",
}


def evaluate_graphs(
    graphs: Iterable[GraphRecord],
    methods: Sequence[str] = FUSION_METHODS,
    evidence_provider: Callable[[GraphRecord], Dict[str, EvidenceVector]] = synthetic_evidence_vectors,
    learned_dependency_provider: Callable[[GraphRecord], object] | None = None,
    precomputed_fusion_records: Sequence[Dict[str, object]] | None = None,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    precomputed_by_graph_method = None
    if precomputed_fusion_records is not None:
        precomputed_by_graph_method = {
            (str(record["perturbation_id"]), str(record["method"])): record
            for record in precomputed_fusion_records
        }
    for graph in graphs:
        evidence_vectors = (
            evidence_provider(graph) if precomputed_by_graph_method is None else None
        )
        oracle = build_oracle_dependencies(graph)
        for method in methods:
            if precomputed_by_graph_method is not None:
                key = (str(graph.perturbation_id or graph.example_id), str(method))
                if key not in precomputed_by_graph_method:
                    raise ValueError(f"missing precomputed fusion record for {key}")
                fusion_record = precomputed_by_graph_method[key]
                probabilities = dict(fusion_record["probabilities"])
                concentration_value = float(fusion_record["concentration"])
                vacuity_value = float(fusion_record["vacuity"])
                effective_independent_count = int(
                    fusion_record["effective_independent_count"]
                )
                has_independent_conflict = bool(
                    fusion_record["has_independent_conflict"]
                )
            elif method == LEARNED_FUSION_METHOD:
                if learned_dependency_provider is None:
                    raise ValueError("learned metrics require a dependency provider")
                dependency = learned_dependency_provider(graph)
                result = fuse_graph(
                    graph,
                    evidence_vectors,
                    method=method,
                    dependency_communities=dependency.communities,
                    effective_independent_count=dependency.effective_independent_count,
                    has_independent_conflict=dependency.has_independent_conflict,
                )
                probabilities = result.probabilities
                concentration_value = result.concentration
                vacuity_value = result.vacuity
                effective_independent_count = result.effective_independent_count
                has_independent_conflict = result.has_independent_conflict
            else:
                assert evidence_vectors is not None
                result = fuse_graph(graph, evidence_vectors, method=method)
                probabilities = result.probabilities
                concentration_value = result.concentration
                vacuity_value = result.vacuity
                effective_independent_count = result.effective_independent_count
                has_independent_conflict = result.has_independent_conflict
            gold_label = str(graph.labels.get("gold_label", graph.target.gold_label))
            rows.append(
                {
                    "base_example_id": graph.base_example_id or graph.example_id,
                    "perturbation_id": graph.perturbation_id or graph.example_id,
                    "perturbation_family": graph.perturbation_family or "base",
                    "split": str(graph.labels.get("split", "unknown")),
                    "method": method,
                    "duplicate_count": int(graph.metadata.get("duplicate_count", 1)),
                    "duplicate_support_count": int(
                        graph.metadata.get(
                            "duplicate_support_count",
                            graph.metadata.get("duplicate_count", 1),
                        )
                    ),
                    "independent_evidence_count": int(
                        graph.metadata.get("independent_evidence_count", 1)
                    ),
                    "oracle_independent_count": oracle.effective_independent_count,
                    "effective_independent_count": effective_independent_count,
                    "effective_independent_count_error": abs(
                        effective_independent_count
                        - oracle.effective_independent_count
                    ),
                    "concentration": concentration_value,
                    "vacuity": vacuity_value,
                    "support_probability": probabilities["support"],
                    "refute_probability": probabilities["refute"],
                    "insufficient_probability": probabilities["insufficient"],
                    "conflict_probability": probabilities["conflict"],
                    "probabilities": probabilities,
                    "gold_label": gold_label,
                    "predicted_label": max(probabilities, key=probabilities.get),
                    "correct": max(probabilities, key=probabilities.get) == gold_label,
                    "nll": _nll(probabilities, gold_label),
                    "brier": _brier_one(probabilities, gold_label),
                    "has_independent_conflict": has_independent_conflict,
                }
            )
    return rows


def summarize_metrics(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    methods = sorted({str(row["method"]) for row in rows})
    summary: List[Dict[str, object]] = []
    for method in methods:
        method_rows = [row for row in rows if row["method"] == method]
        summary.append(
            {
                "method": method,
                "copy_invariance_error": copy_invariance_error(rows, method),
                "evidence_inflation_slope": evidence_inflation_slope(rows, method),
                "independent_evidence_slope": independent_evidence_slope(rows, method),
                "concentration_gap": concentration_gap(rows, method),
                "effective_independent_count_error": _mean(
                    float(row["effective_independent_count_error"])
                    for row in method_rows
                ),
                "rare_refute_retention": rare_refute_retention(rows, method),
                "conflict_preservation_rate": conflict_preservation_rate(rows, method),
                "ece": ece_score(method_rows),
                "brier_score": brier_score(method_rows),
                "nll": _mean(float(row["nll"]) for row in method_rows),
            }
        )
    return summary


def summarize_metrics_by_split(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    split_summaries: List[Dict[str, object]] = []
    for split in sorted({str(row["split"]) for row in rows}):
        split_rows = [row for row in rows if str(row["split"]) == split]
        for summary_row in summarize_metrics(split_rows):
            split_summaries.append({"split": split, **summary_row})
    return split_summaries


def copy_invariance_error(rows: List[Dict[str, object]], method: str) -> float:
    clean_by_base = {
        str(row["base_example_id"]): float(row["concentration"])
        for row in rows
        if row["method"] == method and row["perturbation_family"] == "clean_single"
    }
    errors = []
    for row in rows:
        if row["method"] != method:
            continue
        if str(row["perturbation_family"]) not in {
            "duplicate_x2",
            "duplicate_x5",
            "duplicate_x10",
            "duplicate_tool_result_x2",
            "duplicate_tool_result_x5",
            "duplicate_tool_result_x10",
        }:
            continue
        clean = clean_by_base.get(str(row["base_example_id"]))
        if clean is not None:
            errors.append(abs(float(row["concentration"]) - clean))
    return round(_mean(errors), 10)


def evidence_inflation_slope(rows: List[Dict[str, object]], method: str) -> float:
    points = [
        (float(row["duplicate_count"]), float(row["concentration"]))
        for row in rows
        if row["method"] == method and row["perturbation_family"] in DUPLICATE_FAMILIES
    ]
    return round(_slope(points), 10)


def independent_evidence_slope(rows: List[Dict[str, object]], method: str) -> float:
    points = [
        (float(row["independent_evidence_count"]), float(row["concentration"]))
        for row in rows
        if row["method"] == method
        and row["perturbation_family"]
        in {"clean_single", "independent_support", "clean_trace", "independent_tool_support"}
    ]
    return round(_slope(points), 10)


def concentration_gap(rows: List[Dict[str, object]], method: str) -> float:
    if method == "naive_edl_sum":
        return 0.0
    naive_by_graph = {
        str(row["perturbation_id"]): float(row["concentration"])
        for row in rows
        if row["method"] == "naive_edl_sum"
    }
    gaps = []
    for row in rows:
        if row["method"] == method and str(row["perturbation_id"]) in naive_by_graph:
            gaps.append(naive_by_graph[str(row["perturbation_id"])] - float(row["concentration"]))
    return _mean(gaps)


def rare_refute_retention(rows: List[Dict[str, object]], method: str) -> float:
    values = [
        float(row["refute_probability"]) + float(row["conflict_probability"])
        for row in rows
        if row["method"] == method
        and row["perturbation_family"]
        in {"duplicate_support_plus_rare_refute", "duplicate_success_plus_validator_failure"}
    ]
    return round(_mean(values), 10)


def conflict_preservation_rate(
    rows: List[Dict[str, object]], method: str, threshold: float = 0.35
) -> float:
    values = [
        1.0
        if float(row["refute_probability"]) + float(row["conflict_probability"]) >= threshold
        else 0.0
        for row in rows
        if row["method"] == method
        and row["perturbation_family"]
        in {
            "independent_refute",
            "duplicate_support_plus_rare_refute",
            "independent_policy_refute",
            "duplicate_success_plus_validator_failure",
        }
    ]
    return _mean(values)


def ece_score(rows: List[Dict[str, object]], bins: int = 10) -> float:
    if not rows:
        return 0.0
    bin_rows: List[List[Dict[str, object]]] = [[] for _ in range(bins)]
    for row in rows:
        probabilities = row["probabilities"]
        confidence = max(float(probabilities[state]) for state in STATES)
        index = min(bins - 1, int(confidence * bins))
        bin_rows[index].append(row)
    total = len(rows)
    ece = 0.0
    for bucket in bin_rows:
        if not bucket:
            continue
        avg_confidence = _mean(
            max(float(row["probabilities"][state]) for state in STATES) for row in bucket
        )
        accuracy = _mean(1.0 if _predicted_label(row) == row["gold_label"] else 0.0 for row in bucket)
        ece += len(bucket) / total * abs(avg_confidence - accuracy)
    return ece


def brier_score(rows: List[Dict[str, object]]) -> float:
    return _mean(_brier_one(row["probabilities"], str(row["gold_label"])) for row in rows)


def write_rows_csv(path: str | Path, rows: List[Dict[str, object]]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        output_path.write_text("", encoding="utf-8")
        return
    has_probabilities = "probabilities" in rows[0]
    fieldnames = [key for key in rows[0].keys() if key != "probabilities"]
    if has_probabilities:
        fieldnames += [f"prob_{state}" for state in STATES]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            flat = {key: value for key, value in row.items() if key != "probabilities"}
            if has_probabilities:
                for state in STATES:
                    flat[f"prob_{state}"] = row["probabilities"][state]
            writer.writerow(flat)


def _slope(points: List[tuple]) -> float:
    if len(points) < 2:
        return 0.0
    mean_x = _mean(x for x, _ in points)
    mean_y = _mean(y for _, y in points)
    numerator = sum((x - mean_x) * (y - mean_y) for x, y in points)
    denominator = sum((x - mean_x) ** 2 for x, _ in points)
    if denominator == 0.0:
        return 0.0
    return numerator / denominator


def _nll(probabilities: Dict[str, float], gold_label: str) -> float:
    return -math.log(max(float(probabilities.get(gold_label, 0.0)), 1e-12))


def _brier_one(probabilities: Dict[str, float], gold_label: str) -> float:
    return sum(
        (float(probabilities[state]) - (1.0 if state == gold_label else 0.0)) ** 2
        for state in STATES
    )


def _predicted_label(row: Dict[str, object]) -> str:
    if "predicted_label" in row:
        return str(row["predicted_label"])
    probabilities = row["probabilities"]
    return max(STATES, key=lambda state: float(probabilities[state]))


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    if not values:
        return 0.0
    return sum(values) / len(values)
