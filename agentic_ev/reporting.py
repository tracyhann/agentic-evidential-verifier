from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Iterable, List

from agentic_ev.schema import GraphRecord, STATES


def dataset_stress_summary_rows(
    base_graphs: List[GraphRecord], stressed_graphs: List[GraphRecord]
) -> List[dict]:
    rows: List[dict] = []
    split_counts = Counter(str(graph.labels.get("split", "unknown")) for graph in base_graphs)
    label_counts = Counter(str(graph.labels.get("gold_label", graph.target.gold_label)) for graph in base_graphs)
    source_counts = Counter(str(graph.metadata.get("source_dataset", "unknown")) for graph in base_graphs)
    stress_counts = Counter(str(graph.perturbation_family) for graph in stressed_graphs)
    for name, count in sorted(source_counts.items()):
        rows.append({"section": "base_source", "name": name, "count": count})
    for name in ("train", "dev", "test"):
        rows.append({"section": "base_split", "name": name, "count": split_counts.get(name, 0)})
    for name in STATES:
        rows.append({"section": "base_label", "name": name, "count": label_counts.get(name, 0)})
    for name, count in sorted(stress_counts.items()):
        rows.append({"section": "stress_family", "name": name, "count": count})
    return rows


def main_metrics_table_rows(summary_rows: List[dict]) -> List[dict]:
    wanted = [
        "method",
        "copy_invariance_error",
        "evidence_inflation_slope",
        "independent_evidence_slope",
        "conflict_preservation_rate",
        "rare_refute_retention",
        "effective_independent_count_error",
        "ece",
        "brier_score",
        "nll",
    ]
    return [{key: row[key] for key in wanted} for row in summary_rows]


def ablation_table_rows(summary_rows: List[dict]) -> List[dict]:
    ablation_methods = {
        "naive_edl_sum",
        "source_dedup",
        "semantic_dedup",
        "provenance_only",
        "oracle_provenance_corrected_edl",
    }
    rows = []
    for row in summary_rows:
        if row["method"] not in ablation_methods:
            continue
        rows.append(
            {
                "method": row["method"],
                "duplicate_inflation_slope": row["evidence_inflation_slope"],
                "independent_evidence_slope": row["independent_evidence_slope"],
                "rare_refute_retention": row["rare_refute_retention"],
                "conflict_preservation_rate": row["conflict_preservation_rate"],
                "brier_score": row["brier_score"],
                "ece": row["ece"],
            }
        )
    return rows


def result_narrative_markdown(summary_rows: List[dict]) -> str:
    by_method = {str(row["method"]): row for row in summary_rows}
    naive = by_method["naive_edl_sum"]
    corrected = by_method["oracle_provenance_corrected_edl"]
    return "\n".join(
        [
            "# Initial Result Narrative",
            "",
            "This is a synthetic oracle-fusion mechanism demo.",
            "",
            "Minimal claim: naive EDL fusion increases Dirichlet concentration when dependent evidence is duplicated or transformed. "
            "Oracle provenance-corrected fusion reduces this evidence-mass inflation, remains sensitive to genuinely independent evidence, "
            "and preserves independent conflict under controlled dependency stress tests.",
            "",
            f"Naive duplicate inflation slope: {naive['evidence_inflation_slope']}",
            f"Oracle-corrected duplicate inflation slope: {corrected['evidence_inflation_slope']}",
            f"Oracle-corrected independent evidence slope: {corrected['independent_evidence_slope']}",
            f"Oracle-corrected rare-refute retention: {corrected['rare_refute_retention']}",
            "",
            "This result does not prove full long-horizon trace verification.",
            "It demonstrates the fusion mechanism used by the larger trace-verification framework.",
            "",
        ]
    )


def failure_analysis_markdown(summary_rows: List[dict]) -> str:
    by_method = {str(row["method"]): row for row in summary_rows}
    naive = by_method["naive_edl_sum"]
    corrected = by_method["oracle_provenance_corrected_edl"]
    ece_delta = float(naive["ece"]) - float(corrected["ece"])
    ece_sentence = (
        "ECE worsened for oracle-corrected fusion on this synthetic run."
        if ece_delta <= 0.0
        else "ECE improved for oracle-corrected fusion on this synthetic run."
    )
    return "\n".join(
        [
            "# Failure Analysis",
            "",
            f"- {ece_sentence}",
            "- Oracle dependency labels are an upper bound before learned dependency estimation.",
            "- Synthetic perturbations are cleaner than real trace dependency.",
            "- Same-source chunks are ambiguous because some chunks may contain complementary facts.",
            "- Probability-only baselines use gold/synthetic evidence-derived probabilities, not trained classifiers.",
            "- EDL uncertainty semantics are debated; these results should be described as evidence-mass correction behavior.",
            "",
        ]
    )


def method_diagram_markdown() -> str:
    return "\n".join(
        [
            "# Method Diagram",
            "",
            "```mermaid",
            "flowchart LR",
            "  A[target-centered graph] --> B[gold/synthetic local EDL vectors]",
            "  B --> C[oracle communities]",
            "  C --> D[provenance-corrected fusion]",
            "  D --> E[metrics, plots, and reports]",
            "```",
            "",
        ]
    )


def reproducibility_checklist_markdown(seed: int, base_target_count: int) -> str:
    return "\n".join(
        [
            "# Reproducibility Checklist",
            "",
            "- Dataset versions: synthetic_initial_minimal",
            f"- Perturbation seed and generator config: seed={seed}, base_targets={base_target_count}, 12 stress families",
            "- Model configs: gold_synthetic local EDL vectors; deterministic hashing projector; oracle dependency labels",
            "- Baseline feature-access table: reports/baseline_access_table.csv",
            "- Metric implementation details: agentic_ev/metrics.py and reports/evaluation_acceptance.csv",
            "- Confidence intervals: required plot companion CSV files include bootstrap intervals",
            "- Known limitations: reports/failure_analysis.md",
            "",
        ]
    )


def write_reporting_package(
    *,
    base_graphs: List[GraphRecord],
    stressed_graphs: List[GraphRecord],
    summary_rows: List[dict],
    reports_dir: str | Path,
    seed: int,
) -> None:
    output_dir = Path(reports_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(
        output_dir / "dataset_stress_summary.csv",
        dataset_stress_summary_rows(base_graphs, stressed_graphs),
    )
    write_csv(output_dir / "main_metrics_table.csv", main_metrics_table_rows(summary_rows))
    write_csv(output_dir / "ablation_table.csv", ablation_table_rows(summary_rows))
    (output_dir / "result_narrative.md").write_text(
        result_narrative_markdown(summary_rows), encoding="utf-8"
    )
    (output_dir / "failure_analysis.md").write_text(
        failure_analysis_markdown(summary_rows), encoding="utf-8"
    )
    (output_dir / "method_diagram.md").write_text(
        method_diagram_markdown(), encoding="utf-8"
    )
    (output_dir / "reproducibility_checklist.md").write_text(
        reproducibility_checklist_markdown(seed, len(base_graphs)), encoding="utf-8"
    )


def write_csv(path: str | Path, rows: List[dict]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        output_path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
