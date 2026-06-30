from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Iterable, List

from agentic_ev.io import write_jsonl
from agentic_ev.schema import GraphRecord, STATES, validate_graph_record


def write_data_preparation_artifacts(
    *,
    base_graphs: List[GraphRecord],
    stressed_graphs: List[GraphRecord],
    data_dir: str | Path,
    reports_dir: str | Path,
    audit_sample_size: int = 200,
) -> None:
    data_path = Path(data_dir)
    reports_path = Path(reports_dir)
    data_path.mkdir(parents=True, exist_ok=True)
    reports_path.mkdir(parents=True, exist_ok=True)

    write_split_jsonl(base_graphs, data_path)
    (data_path / "schema.graph.json").write_text(
        json.dumps(graph_json_schema(), indent=2, sort_keys=True), encoding="utf-8"
    )
    write_jsonl(
        data_path / "human_audit_sample.jsonl",
        stressed_graphs[: min(audit_sample_size, len(stressed_graphs))],
    )
    (reports_path / "schema_validation_report.md").write_text(
        schema_validation_report(base_graphs, stressed_graphs), encoding="utf-8"
    )
    (reports_path / "data_volume_report.md").write_text(
        data_volume_report(base_graphs, stressed_graphs), encoding="utf-8"
    )


def write_split_jsonl(
    base_graphs: Iterable[GraphRecord],
    data_dir: str | Path,
    *,
    prefix: str = "base_graphs",
) -> None:
    split_groups = {"train": [], "dev": [], "test": []}
    for graph in base_graphs:
        split = str(graph.labels.get("split", "train"))
        split_groups.setdefault(split, []).append(graph)
    for split in ("train", "dev", "test"):
        write_jsonl(Path(data_dir) / f"{prefix}.{split}.jsonl", split_groups[split])


def graph_json_schema() -> dict:
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "TargetCenteredGraphRecord",
        "type": "object",
        "required": [
            "example_id",
            "target",
            "evidence_nodes",
            "candidate_support_edges",
            "provenance_edges",
            "labels",
            "metadata",
        ],
        "properties": {
            "example_id": {"type": "string"},
            "target": {
                "type": "object",
                "required": ["target_id", "target_type", "content", "gold_label"],
                "properties": {
                    "target_id": {"type": "string"},
                    "target_type": {"type": "string"},
                    "content": {"type": "string"},
                    "gold_label": {"enum": list(STATES)},
                },
            },
            "evidence_nodes": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "required": ["node_id", "node_type", "content", "stance_label"],
                    "properties": {
                        "node_id": {"type": "string"},
                        "node_type": {"type": "string"},
                        "content": {"type": "string"},
                        "source_id": {"type": ["string", "null"]},
                        "document_id": {"type": ["string", "null"]},
                        "chunk_id": {"type": ["string", "null"]},
                        "stance_label": {"type": "string"},
                        "generation_tag": {"type": ["string", "null"]},
                        "metadata": {"type": "object"},
                    },
                },
            },
            "candidate_support_edges": {"type": "array"},
            "provenance_edges": {"type": "array"},
            "labels": {"type": "object"},
            "metadata": {"type": "object"},
            "perturbation_id": {"type": ["string", "null"]},
            "base_example_id": {"type": ["string", "null"]},
            "perturbation_family": {"type": ["string", "null"]},
            "oracle_dependency_edges": {"type": "array"},
            "oracle_communities": {"type": "array"},
            "expected_mass_behavior": {"type": ["string", "null"]},
        },
    }


def schema_validation_report(
    base_graphs: List[GraphRecord], stressed_graphs: List[GraphRecord]
) -> str:
    all_graphs = base_graphs + stressed_graphs
    invalid = [
        (graph.example_id, validate_graph_record(graph))
        for graph in all_graphs
        if validate_graph_record(graph)
    ]
    lines = [
        "# Schema Validation Report",
        "",
        f"Total emitted graphs: {len(all_graphs)}",
        f"Base graphs: {len(base_graphs)}",
        f"Stressed graphs: {len(stressed_graphs)}",
        f"Invalid graphs: {len(invalid)}",
        "",
    ]
    if invalid:
        lines.append("Validation result: failures found.")
        for example_id, errors in invalid[:20]:
            lines.append(f"- `{example_id}`: {'; '.join(errors)}")
    else:
        lines.append("Validation result: 100 percent of emitted graphs validate.")
    lines.append("")
    return "\n".join(lines)


def data_volume_report(
    base_graphs: List[GraphRecord], stressed_graphs: List[GraphRecord]
) -> str:
    split_counts = Counter(str(graph.labels.get("split", "unknown")) for graph in base_graphs)
    label_counts = Counter(str(graph.labels.get("gold_label", graph.target.gold_label)) for graph in base_graphs)
    stress_counts = Counter(str(graph.perturbation_family) for graph in stressed_graphs)
    source_datasets = sorted(
        {str(graph.metadata.get("source_dataset", "unknown")) for graph in base_graphs}
    )
    lines = [
        "# Data Volume Report",
        "",
        "Real data pulled: no",
        f"Source datasets represented: {', '.join(source_datasets)}",
        f"Base target-centered graphs: {len(base_graphs)}",
        f"Stressed graph examples: {len(stressed_graphs)}",
        "",
        "## Base Splits",
        "",
    ]
    for split in ("train", "dev", "test"):
        lines.append(f"- {split}: {split_counts.get(split, 0)}")
    lines.extend(["", "## Base Label Balance", ""])
    for label in STATES:
        lines.append(f"- {label}: {label_counts.get(label, 0)}")
    lines.extend(["", "## Stress Families", ""])
    for family, count in sorted(stress_counts.items()):
        lines.append(f"- {family}: {count}")
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "This initial run uses synthetic graph records and gold/synthetic local EDL vectors.",
            "AVeriTeC, FEVER, and RAGTruth adapters are explicit placeholders only.",
            "",
        ]
    )
    return "\n".join(lines)
