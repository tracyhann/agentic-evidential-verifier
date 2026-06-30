from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import yaml

from agentic_ev.adapters import (
    AVeriTeCAdapter,
    FEVERAdapter,
    RAGTruthAdapter,
    RealDataFormatError,
    RealDataMissingError,
)
from agentic_ev.baselines import baseline_records, baseline_report, write_baseline_access_csv
from agentic_ev.data_preparation import (
    graph_json_schema,
    schema_validation_report,
    write_split_jsonl,
)
from agentic_ev.evaluation import (
    evaluation_acceptance_rows,
    evaluation_report,
    write_evaluation_acceptance_csv,
)
from agentic_ev.fusion import REAL_FUSION_METHODS, fusion_records, fusion_report
from agentic_ev.io import write_dict_jsonl, write_jsonl
from agentic_ev.learned_dependency import (
    build_learned_dependency_result,
    learned_dependency_metrics,
    learned_dependency_pair_records,
    learned_dependency_report,
    train_dependency_estimator,
)
from agentic_ev.metrics import (
    evaluate_graphs,
    summarize_metrics,
    summarize_metrics_by_split,
    write_rows_csv,
)
from agentic_ev.oracle import oracle_dependency_records, oracle_dependency_report
from agentic_ev.plotting import emit_required_plots
from agentic_ev.projector import projector_diagnostics_report
from agentic_ev.schema import GraphRecord, ValidationError, validate_graph_record
from agentic_ev.stress import generate_stress_graphs
from agentic_ev.trained_edl import (
    train_edl_scorer,
    trained_edl_diagnostics_report,
)


class RealExperimentConfigError(ValueError):
    """Raised when real experiment config cannot produce a real-data run."""


DEFAULT_CONFIG = {
    "seed": 20260625,
    "output_dir": "outputs/real_experiment",
    "max_base_targets": None,
    "methods": list(REAL_FUSION_METHODS),
    "bootstrap_samples": 200,
    "edl_epochs": 30,
    "edl_learning_rate": 0.25,
    "dependency_epochs": 30,
    "dependency_learning_rate": 0.3,
    "dependency_threshold": 0.5,
}


def run_real_experiment(config: Dict[str, Any]) -> Dict[str, Any]:
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(config)
    datasets = cfg.get("datasets") or []
    if not datasets:
        raise RealExperimentConfigError(
            "Real experiment requires at least one real dataset local file. "
            "Set datasets in the config instead of relying on synthetic fallback."
        )

    seed = int(cfg["seed"])
    output_dir = Path(str(cfg["output_dir"]))
    data_dir = output_dir / "data"
    metrics_dir = output_dir / "metrics"
    plots_dir = output_dir / "plots"
    reports_dir = output_dir / "reports"
    models_dir = output_dir / "models"
    for directory in (data_dir, metrics_dir, plots_dir, reports_dir, models_dir):
        directory.mkdir(parents=True, exist_ok=True)

    base_graphs = _load_base_graphs(datasets)
    max_base_targets = cfg.get("max_base_targets")
    if max_base_targets is not None:
        base_graphs = base_graphs[: int(max_base_targets)]
    if not base_graphs:
        raise RealExperimentConfigError("Real adapters produced no base graphs")
    _validate_all(base_graphs)

    stressed_graphs = generate_stress_graphs(base_graphs, seed=seed)
    _validate_all(stressed_graphs)
    train_graphs = _training_graphs(base_graphs)
    train_stressed = _training_stressed_graphs(base_graphs, stressed_graphs)

    edl_scorer = train_edl_scorer(
        train_graphs,
        epochs=int(cfg["edl_epochs"]),
        learning_rate=float(cfg["edl_learning_rate"]),
    )
    dependency_estimator = train_dependency_estimator(
        train_stressed,
        epochs=int(cfg["dependency_epochs"]),
        learning_rate=float(cfg["dependency_learning_rate"]),
        threshold=float(cfg["dependency_threshold"]),
    )

    learned_dependency_provider = _cached_learned_dependency_provider(
        dependency_estimator
    )

    methods = tuple(cfg.get("methods") or REAL_FUSION_METHODS)

    write_jsonl(data_dir / "base_graphs.jsonl", base_graphs)
    write_jsonl(data_dir / "stress_graphs.jsonl", stressed_graphs)
    write_split_jsonl(base_graphs, data_dir)
    write_split_jsonl(stressed_graphs, data_dir, prefix="stress_graphs")
    (data_dir / "schema.graph.json").write_text(
        json.dumps(graph_json_schema(), indent=2, sort_keys=True), encoding="utf-8"
    )
    write_jsonl(data_dir / "human_audit_sample.jsonl", stressed_graphs[:200])
    (reports_dir / "schema_validation_report.md").write_text(
        schema_validation_report(base_graphs, stressed_graphs), encoding="utf-8"
    )
    (reports_dir / "data_volume_report.md").write_text(
        _real_data_volume_report(base_graphs, stressed_graphs, datasets),
        encoding="utf-8",
    )
    (reports_dir / "projector_diagnostics.md").write_text(
        projector_diagnostics_report(base_graphs), encoding="utf-8"
    )

    local_records = edl_scorer.local_edl_records(stressed_graphs)
    write_dict_jsonl(data_dir / "trained_local_evidence.jsonl", local_records)
    edl_scorer.write(models_dir / "trained_local_edl.json")
    (reports_dir / "trained_local_edl_diagnostics.md").write_text(
        trained_edl_diagnostics_report(local_records, edl_scorer), encoding="utf-8"
    )
    evidence_provider = _local_evidence_provider(local_records)

    oracle_records = oracle_dependency_records(stressed_graphs)
    write_dict_jsonl(data_dir / "oracle_dependencies.jsonl", oracle_records)
    (reports_dir / "oracle_dependency_report.md").write_text(
        oracle_dependency_report(oracle_records), encoding="utf-8"
    )

    learned_pair_records = learned_dependency_pair_records(
        stressed_graphs, dependency_estimator
    )
    learned_metrics = learned_dependency_metrics(learned_pair_records)
    write_dict_jsonl(
        data_dir / "learned_dependency_estimator_pairs.jsonl", learned_pair_records
    )
    write_rows_csv(reports_dir / "learned_dependency_estimator_metrics.csv", learned_metrics)
    dependency_estimator.write(models_dir / "trained_dependency_estimator.json")
    (reports_dir / "learned_dependency_estimator_report.md").write_text(
        learned_dependency_report(
            learned_pair_records, learned_metrics, dependency_estimator
        ),
        encoding="utf-8",
    )

    fusion_output_records = fusion_records(
        stressed_graphs,
        methods=methods,
        evidence_provider=evidence_provider,
        learned_dependency_provider=learned_dependency_provider,
    )
    write_dict_jsonl(data_dir / "fusion_results.jsonl", fusion_output_records)
    (reports_dir / "fusion_report.md").write_text(
        fusion_report(fusion_output_records), encoding="utf-8"
    )

    baseline_output_records = baseline_records(
        stressed_graphs,
        evidence_provider=evidence_provider,
        precomputed_fusion_records=fusion_output_records,
    )
    write_dict_jsonl(data_dir / "baseline_results.jsonl", baseline_output_records)
    write_baseline_access_csv(reports_dir / "baseline_access_table.csv")
    (reports_dir / "baseline_report.md").write_text(
        baseline_report(baseline_output_records), encoding="utf-8"
    )

    result_rows = evaluate_graphs(
        stressed_graphs,
        methods=methods,
        evidence_provider=evidence_provider,
        learned_dependency_provider=learned_dependency_provider,
        precomputed_fusion_records=fusion_output_records,
    )
    summary_rows = summarize_metrics(result_rows)
    summary_by_split_rows = summarize_metrics_by_split(result_rows)
    write_rows_csv(metrics_dir / "per_graph_results.csv", result_rows)
    write_rows_csv(metrics_dir / "summary.csv", summary_rows)
    write_rows_csv(metrics_dir / "summary_by_split.csv", summary_by_split_rows)
    for split in ("train", "dev", "test"):
        split_rows = [row for row in result_rows if row["split"] == split]
        write_rows_csv(metrics_dir / f"summary.{split}.csv", summarize_metrics(split_rows))
    (metrics_dir / "summary.json").write_text(
        json.dumps(summary_rows, indent=2, sort_keys=True), encoding="utf-8"
    )
    (metrics_dir / "summary_by_split.json").write_text(
        json.dumps(summary_by_split_rows, indent=2, sort_keys=True), encoding="utf-8"
    )
    acceptance_rows = evaluation_acceptance_rows(summary_rows)
    write_evaluation_acceptance_csv(
        reports_dir / "evaluation_acceptance.csv", acceptance_rows
    )
    (reports_dir / "evaluation_report.md").write_text(
        evaluation_report(acceptance_rows, base_target_count=len(base_graphs)),
        encoding="utf-8",
    )
    (reports_dir / "real_experiment_report.md").write_text(
        _real_experiment_report(
            base_graphs=base_graphs,
            stressed_graphs=stressed_graphs,
            datasets=datasets,
            local_records=local_records,
            learned_pair_records=learned_pair_records,
            summary_rows=summary_rows,
        ),
        encoding="utf-8",
    )
    plot_paths = emit_required_plots(
        result_rows,
        plots_dir,
        methods=methods,
        bootstrap_samples=int(cfg["bootstrap_samples"]),
        seed=seed,
    )

    run_summary = {
        "data_mode": "real_local_files",
        "synthetic_fallback_used": False,
        "base_graphs": len(base_graphs),
        "stressed_graphs": len(stressed_graphs),
        "trained_local_edl": True,
        "trained_dependency_estimator": True,
        "methods": list(methods),
        "output_dir": str(output_dir),
        "metrics_summary": str(metrics_dir / "summary.csv"),
        "metrics_summary_by_split": str(metrics_dir / "summary_by_split.csv"),
        "plots": [str(path) for path in plot_paths if path.suffix == ".png"],
    }
    (output_dir / "run_summary.json").write_text(
        json.dumps(run_summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    return run_summary


def load_config(path: str | None) -> Dict[str, Any]:
    if not path:
        return {}
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(config_path)
    data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError("config must contain a mapping")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the real-data training experiment.")
    parser.add_argument("--config", default=None, help="YAML config path")
    parser.add_argument("--output-dir", default=None, help="Override output directory")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.output_dir:
        config["output_dir"] = args.output_dir
    try:
        summary = run_real_experiment(config)
    except (RealExperimentConfigError, RealDataMissingError, RealDataFormatError) as exc:
        raise SystemExit(f"real experiment configuration error: {exc}") from None
    print(json.dumps(summary, indent=2, sort_keys=True))


def _load_base_graphs(datasets: List[dict]) -> List[GraphRecord]:
    graphs: List[GraphRecord] = []
    for dataset in datasets:
        if not isinstance(dataset, dict):
            raise RealExperimentConfigError("dataset entries must be mappings")
        name = str(dataset.get("name", "")).lower()
        path = str(dataset.get("path", ""))
        split = str(dataset.get("split", "train"))
        limit = dataset.get("limit")
        adapter_cls = {
            "averitec": AVeriTeCAdapter,
            "fever": FEVERAdapter,
            "ragtruth": RAGTruthAdapter,
        }.get(name)
        if adapter_cls is None:
            raise RealExperimentConfigError(f"unknown real dataset adapter: {name}")
        graphs.extend(
            adapter_cls(
                path=path,
                split=split,
                limit=int(limit) if limit is not None else None,
            ).load_base_graphs()
        )
    return graphs


def _training_graphs(base_graphs: List[GraphRecord]) -> List[GraphRecord]:
    train = [graph for graph in base_graphs if graph.labels.get("split") == "train"]
    return train or base_graphs


def _training_stressed_graphs(
    base_graphs: List[GraphRecord], stressed_graphs: List[GraphRecord]
) -> List[GraphRecord]:
    train_base_ids = {graph.example_id for graph in _training_graphs(base_graphs)}
    return [
        graph
        for graph in stressed_graphs
        if (graph.base_example_id or graph.example_id) in train_base_ids
    ]


def _cached_learned_dependency_provider(dependency_estimator):
    cache = {}

    def provider(graph: GraphRecord):
        key = graph.example_id
        if key not in cache:
            cache[key] = build_learned_dependency_result(graph, dependency_estimator)
        return cache[key]

    return provider


def _local_evidence_provider(local_records: List[dict]):
    evidence_by_graph: Dict[str, Dict[str, dict]] = {}
    for record in local_records:
        graph_key = str(record["perturbation_id"])
        evidence_by_graph.setdefault(graph_key, {})[str(record["node_id"])] = dict(
            record["evidence"]
        )

    def provider(graph: GraphRecord) -> Dict[str, dict]:
        graph_key = str(graph.perturbation_id or graph.example_id)
        if graph_key not in evidence_by_graph:
            raise ValueError(f"missing local evidence records for {graph_key}")
        return evidence_by_graph[graph_key]

    return provider


def _validate_all(graphs: List[GraphRecord]) -> None:
    errors = []
    for graph in graphs:
        graph_errors = validate_graph_record(graph)
        if graph_errors:
            errors.append({graph.example_id: graph_errors})
    if errors:
        raise ValidationError(json.dumps(errors, indent=2))


def _real_data_volume_report(
    base_graphs: List[GraphRecord],
    stressed_graphs: List[GraphRecord],
    datasets: List[dict],
) -> str:
    split_counts = Counter(str(graph.labels.get("split", "unknown")) for graph in base_graphs)
    label_counts = Counter(str(graph.labels.get("gold_label", graph.target.gold_label)) for graph in base_graphs)
    source_counts = Counter(str(graph.metadata.get("source_dataset", "unknown")) for graph in base_graphs)
    stress_counts = Counter(str(graph.perturbation_family) for graph in stressed_graphs)
    lines = [
        "# Data Volume Report",
        "",
        "Real local dataset files loaded: yes",
        "Synthetic fallback used: no",
        f"Base target-centered graphs: {len(base_graphs)}",
        f"Stressed graph examples: {len(stressed_graphs)}",
        "",
        "## Configured Dataset Files",
        "",
    ]
    for dataset in datasets:
        lines.append(
            f"- {dataset.get('name')}: {dataset.get('path')} "
            f"(split={dataset.get('split', 'train')})"
        )
    lines.extend(["", "## Source Datasets", ""])
    for source, count in sorted(source_counts.items()):
        lines.append(f"- {source}: {count}")
    lines.extend(["", "## Base Splits", ""])
    for split, count in sorted(split_counts.items()):
        lines.append(f"- {split}: {count}")
    lines.extend(["", "## Base Label Balance", ""])
    for label, count in sorted(label_counts.items()):
        lines.append(f"- {label}: {count}")
    lines.extend(["", "## Stress Families", ""])
    for family, count in sorted(stress_counts.items()):
        lines.append(f"- {family}: {count}")
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "Base graphs are converted from local real dataset files.",
            "Dependency stress examples are controlled perturbations generated from those real base graphs.",
            "",
        ]
    )
    return "\n".join(lines)


def _real_experiment_report(
    *,
    base_graphs: List[GraphRecord],
    stressed_graphs: List[GraphRecord],
    datasets: List[dict],
    local_records: List[dict],
    learned_pair_records: List[dict],
    summary_rows: List[dict],
) -> str:
    source_counts = Counter(str(graph.metadata.get("source_dataset", "unknown")) for graph in base_graphs)
    methods = sorted(str(row["method"]) for row in summary_rows)
    return "\n".join(
        [
            "# Real Experiment Report",
            "",
            "Data mode: real_local_files",
            "Synthetic fallback used: no",
            "Trained local EDL scorer: yes",
            "Trained dependency estimator: yes",
            "Large pretrained encoder fine-tuned: no",
            f"Base graphs: {len(base_graphs)}",
            f"Stressed graphs: {len(stressed_graphs)}",
            f"Local EDL records: {len(local_records)}",
            f"Learned dependency pair records: {len(learned_pair_records)}",
            f"Methods: {', '.join(methods)}",
            "",
            "## Dataset Files",
            "",
            *[
                f"- {dataset.get('name')}: {dataset.get('path')}"
                for dataset in datasets
            ],
            "",
            "## Source Counts",
            "",
            *[f"- {source}: {count}" for source, count in sorted(source_counts.items())],
            "",
            "## Scope",
            "",
            "This run trains lightweight local modules on local real dataset files and controlled dependency stress graphs.",
            "It does not download datasets, train a large encoder, or prove long-horizon trace reasoning.",
            "",
        ]
    )


if __name__ == "__main__":
    main()
