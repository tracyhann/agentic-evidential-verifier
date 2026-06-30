from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Sequence

from agentic_ev.edl import (
    EvidenceVector,
    alpha_from_evidence,
    probabilities_from_alpha,
    synthetic_evidence_vectors,
)
from agentic_ev.fusion import FUSION_METHODS, fusion_records
from agentic_ev.schema import EvidenceNode, GraphRecord, STATES

PROBABILITY_BASELINES = ("softmax_mean", "softmax_source_vote")
BASELINE_METHODS = FUSION_METHODS + PROBABILITY_BASELINES


def baseline_access_table() -> List[dict]:
    return [
        _access_row(
            "naive_edl_sum",
            "Naive EDL sum",
            is_edl=True,
            uses_text_content=False,
            uses_source_document_ids=False,
            uses_parent_derivation_links=False,
            uses_oracle_dependency_labels=False,
            expected_limitation="Inflates concentration under duplicate evidence.",
        ),
        _access_row(
            "softmax_mean",
            "Probability-only softmax mean over local node probabilities",
            is_edl=False,
            uses_text_content=False,
            uses_source_document_ids=False,
            uses_parent_derivation_links=False,
            uses_oracle_dependency_labels=False,
            expected_limitation="Does not expose or correct Dirichlet evidence mass.",
        ),
        _access_row(
            "softmax_source_vote",
            "Probability-only source-deduplicated vote",
            is_edl=False,
            uses_text_content=False,
            uses_source_document_ids=True,
            uses_parent_derivation_links=False,
            uses_oracle_dependency_labels=False,
            expected_limitation="Misses paraphrase, summary, and memory reuse dependencies.",
        ),
        _access_row(
            "source_dedup",
            "EDL source/document deduplication",
            is_edl=True,
            uses_text_content=False,
            uses_source_document_ids=True,
            uses_parent_derivation_links=False,
            uses_oracle_dependency_labels=False,
            expected_limitation="Misses derivatives that keep distinct source metadata.",
        ),
        _access_row(
            "semantic_dedup",
            "EDL semantic-only deduplication",
            is_edl=True,
            uses_text_content=True,
            uses_source_document_ids=False,
            uses_parent_derivation_links=False,
            uses_oracle_dependency_labels=False,
            expected_limitation="Can confuse semantic similarity with dependence.",
        ),
        _access_row(
            "provenance_only",
            "EDL provenance-only correction",
            is_edl=True,
            uses_text_content=False,
            uses_source_document_ids=True,
            uses_parent_derivation_links=True,
            uses_oracle_dependency_labels=False,
            expected_limitation="Cannot detect untagged semantic duplicates.",
        ),
        _access_row(
            "oracle_provenance_corrected_edl",
            "Oracle provenance-corrected EDL",
            is_edl=True,
            uses_text_content=False,
            uses_source_document_ids=True,
            uses_parent_derivation_links=True,
            uses_oracle_dependency_labels=True,
            expected_limitation="Upper bound for the first experiment, not a learned estimator.",
        ),
    ]


def baseline_records(
    graphs: Iterable[GraphRecord],
    methods: Sequence[str] = BASELINE_METHODS,
    evidence_provider: Callable[[GraphRecord], Dict[str, EvidenceVector]] = synthetic_evidence_vectors,
    precomputed_fusion_records: Sequence[dict] | None = None,
) -> List[dict]:
    graphs = list(graphs)
    records: List[dict] = []
    fusion_methods = [method for method in methods if method in FUSION_METHODS]
    if fusion_methods:
        source_records = (
            precomputed_fusion_records
            if precomputed_fusion_records is not None
            else fusion_records(
                graphs, methods=fusion_methods, evidence_provider=evidence_provider
            )
        )
        for record in source_records:
            if record["method"] not in fusion_methods:
                continue
            enriched = dict(record)
            enriched["edl_mass_exposed"] = True
            records.append(enriched)
    probability_methods = [method for method in methods if method in PROBABILITY_BASELINES]
    for graph in graphs:
        for method in probability_methods:
            probabilities = _probability_baseline(graph, method, evidence_provider)
            records.append(
                {
                    "base_example_id": graph.base_example_id or graph.example_id,
                    "perturbation_id": graph.perturbation_id or graph.example_id,
                    "perturbation_family": graph.perturbation_family or "base",
                    "method": method,
                    "probabilities": probabilities,
                    "support_probability": probabilities["support"],
                    "refute_probability": probabilities["refute"],
                    "conflict_probability": probabilities["conflict"],
                    "concentration": None,
                    "vacuity": None,
                    "inflation_gap_vs_naive": None,
                    "effective_independent_count": None,
                    "has_independent_conflict": None,
                    "edl_mass_exposed": False,
                }
            )
    return records


def baseline_report(records: List[dict]) -> str:
    access_rows = baseline_access_table()
    implemented = {str(record["method"]) for record in records}
    non_edl_count = sum(
        1
        for row in access_rows
        if row["method"] in implemented and not bool(row["is_edl"])
    )
    semantic_only = "semantic_dedup" in implemented
    oracle_labeled = any(
        row["method"] == "oracle_provenance_corrected_edl"
        and row["uses_oracle_dependency_labels"]
        for row in access_rows
    )
    lines = [
        "# Baseline Report",
        "",
        f"Baseline records: {len(records)}",
        f"Implemented methods: {', '.join(sorted(implemented))}",
        f"At least two non-EDL baselines implemented: {'yes' if non_edl_count >= 2 else 'no'}",
        f"Semantic-only baseline included: {'yes' if semantic_only else 'no'}",
        f"Oracle baseline clearly labeled: {'yes' if oracle_labeled else 'no'}",
        "",
        "## Feature Access Table",
        "",
        "| Method | EDL | Text | Source/document IDs | Parent links | Oracle labels | Gold labels | Limitation |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in access_rows:
        lines.append(
            "| {method} | {is_edl} | {uses_text_content} | {uses_source_document_ids} | "
            "{uses_parent_derivation_links} | {uses_oracle_dependency_labels} | "
            "{uses_gold_labels} | {expected_limitation} |".format(**row)
        )
    lines.extend(
        [
            "",
            "Probability-only baselines use local gold/synthetic evidence-derived probabilities, not trained classifiers.",
            "No LLM/checker judge baseline is run in the initial minimal experiment.",
            "",
        ]
    )
    return "\n".join(lines)


def write_baseline_access_csv(path: str | Path) -> None:
    rows = baseline_access_table()
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _access_row(
    method: str,
    description: str,
    *,
    is_edl: bool,
    uses_text_content: bool,
    uses_source_document_ids: bool,
    uses_parent_derivation_links: bool,
    uses_oracle_dependency_labels: bool,
    expected_limitation: str,
) -> dict:
    return {
        "method": method,
        "description": description,
        "is_implemented": True,
        "is_edl": is_edl,
        "uses_text_content": uses_text_content,
        "uses_source_document_ids": uses_source_document_ids,
        "uses_parent_derivation_links": uses_parent_derivation_links,
        "uses_oracle_dependency_labels": uses_oracle_dependency_labels,
        "uses_perturbation_family": False,
        "uses_gold_labels": False,
        "expected_limitation": expected_limitation,
    }


def _probability_baseline(
    graph: GraphRecord,
    method: str,
    evidence_provider: Callable[[GraphRecord], Dict[str, EvidenceVector]],
) -> dict:
    evidence_vectors = evidence_provider(graph)
    if method == "softmax_mean":
        node_groups = [[node] for node in graph.evidence_nodes]
    elif method == "softmax_source_vote":
        node_groups = _source_groups(graph.evidence_nodes)
    else:
        raise ValueError(f"unknown probability baseline: {method}")
    group_probabilities = []
    for group in node_groups:
        vectors = [evidence_vectors[node.node_id] for node in group]
        pooled = {state: max(vector[state] for vector in vectors) for state in STATES}
        group_probabilities.append(probabilities_from_alpha(alpha_from_evidence(pooled)))
    probabilities = {
        state: sum(group[state] for group in group_probabilities) / len(group_probabilities)
        for state in STATES
    }
    total = sum(probabilities.values())
    return {state: probabilities[state] / total for state in STATES}


def _source_groups(nodes: List[EvidenceNode]) -> List[List[EvidenceNode]]:
    groups: dict[tuple, List[EvidenceNode]] = {}
    for node in nodes:
        key = (node.source_id or node.node_id, node.document_id or node.node_id)
        groups.setdefault(key, []).append(node)
    return list(groups.values())
