from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import yaml

from agentic_ev.adapters import SyntheticGraphAdapter
from agentic_ev.baselines import (
    baseline_records,
    baseline_report,
    write_baseline_access_csv,
)
from agentic_ev.data_preparation import write_data_preparation_artifacts
from agentic_ev.dependency_estimator import (
    dependency_estimator_metrics,
    dependency_estimator_records,
    dependency_estimator_report,
    write_dependency_estimator_metrics_csv,
)
from agentic_ev.edl import local_edl_diagnostics_report, local_edl_records
from agentic_ev.evaluation import (
    evaluation_acceptance_rows,
    evaluation_report,
    write_evaluation_acceptance_csv,
)
from agentic_ev.fusion import FUSION_METHODS, fusion_records, fusion_report
from agentic_ev.io import write_dict_jsonl, write_jsonl
from agentic_ev.metrics import evaluate_graphs, summarize_metrics, write_rows_csv
from agentic_ev.oracle import oracle_dependency_records, oracle_dependency_report
from agentic_ev.plotting import emit_required_plots
from agentic_ev.projector import projector_diagnostics_report
from agentic_ev.reporting import write_reporting_package
from agentic_ev.schema import ValidationError, validate_graph_record
from agentic_ev.stress import generate_stress_graphs

DEFAULT_CONFIG = {
    "seed": 20260625,
    "base_targets": 300,
    "output_dir": "outputs/initial_minimal",
    "methods": list(FUSION_METHODS),
    "bootstrap_samples": 200,
}


def run_initial_experiment(config: Dict[str, Any]) -> Dict[str, Any]:
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(config)
    seed = int(cfg["seed"])
    base_targets = int(cfg["base_targets"])
    output_dir = Path(str(cfg["output_dir"]))
    methods = tuple(cfg.get("methods") or FUSION_METHODS)
    bootstrap_samples = int(cfg.get("bootstrap_samples", 200))

    data_dir = output_dir / "data"
    metrics_dir = output_dir / "metrics"
    plots_dir = output_dir / "plots"
    reports_dir = output_dir / "reports"
    data_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    base_graphs = SyntheticGraphAdapter(count=base_targets, seed=seed).load_base_graphs()
    stressed_graphs = generate_stress_graphs(base_graphs, seed=seed)
    _validate_all(base_graphs + stressed_graphs)

    write_jsonl(data_dir / "base_graphs.jsonl", base_graphs)
    write_jsonl(data_dir / "stress_graphs.jsonl", stressed_graphs)
    write_data_preparation_artifacts(
        base_graphs=base_graphs,
        stressed_graphs=stressed_graphs,
        data_dir=data_dir,
        reports_dir=reports_dir,
    )
    (reports_dir / "projector_diagnostics.md").write_text(
        projector_diagnostics_report(base_graphs), encoding="utf-8"
    )
    local_records = local_edl_records(stressed_graphs)
    write_dict_jsonl(data_dir / "local_evidence.jsonl", local_records)
    (reports_dir / "local_edl_diagnostics.md").write_text(
        local_edl_diagnostics_report(local_records), encoding="utf-8"
    )
    oracle_records = oracle_dependency_records(stressed_graphs)
    write_dict_jsonl(data_dir / "oracle_dependencies.jsonl", oracle_records)
    (reports_dir / "oracle_dependency_report.md").write_text(
        oracle_dependency_report(oracle_records), encoding="utf-8"
    )
    fusion_output_records = fusion_records(stressed_graphs, methods=methods)
    write_dict_jsonl(data_dir / "fusion_results.jsonl", fusion_output_records)
    (reports_dir / "fusion_report.md").write_text(
        fusion_report(fusion_output_records), encoding="utf-8"
    )
    baseline_output_records = baseline_records(stressed_graphs)
    write_dict_jsonl(data_dir / "baseline_results.jsonl", baseline_output_records)
    write_baseline_access_csv(reports_dir / "baseline_access_table.csv")
    (reports_dir / "baseline_report.md").write_text(
        baseline_report(baseline_output_records), encoding="utf-8"
    )
    dependency_pair_records = dependency_estimator_records(stressed_graphs)
    dependency_metrics = dependency_estimator_metrics(dependency_pair_records)
    write_dict_jsonl(data_dir / "dependency_estimator_pairs.jsonl", dependency_pair_records)
    write_dependency_estimator_metrics_csv(
        reports_dir / "dependency_estimator_metrics.csv", dependency_metrics
    )
    (reports_dir / "dependency_estimator_report.md").write_text(
        dependency_estimator_report(dependency_pair_records, dependency_metrics),
        encoding="utf-8",
    )

    result_rows = evaluate_graphs(stressed_graphs, methods=methods)
    summary_rows = summarize_metrics(result_rows)
    write_rows_csv(metrics_dir / "per_graph_results.csv", result_rows)
    write_rows_csv(metrics_dir / "summary.csv", summary_rows)
    (metrics_dir / "summary.json").write_text(
        json.dumps(summary_rows, indent=2, sort_keys=True), encoding="utf-8"
    )
    acceptance_rows = evaluation_acceptance_rows(summary_rows)
    write_evaluation_acceptance_csv(
        reports_dir / "evaluation_acceptance.csv", acceptance_rows
    )
    (reports_dir / "evaluation_report.md").write_text(
        evaluation_report(acceptance_rows, base_target_count=len(base_graphs)),
        encoding="utf-8",
    )
    write_reporting_package(
        base_graphs=base_graphs,
        stressed_graphs=stressed_graphs,
        summary_rows=summary_rows,
        reports_dir=reports_dir,
        seed=seed,
    )
    plot_paths = emit_required_plots(
        result_rows,
        plots_dir,
        methods=methods,
        bootstrap_samples=bootstrap_samples,
        seed=seed,
    )

    run_summary = {
        "base_graphs": len(base_graphs),
        "stressed_graphs": len(stressed_graphs),
        "methods": list(methods),
        "output_dir": str(output_dir),
        "metrics_summary": str(metrics_dir / "summary.csv"),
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="YAML config path")
    parser.add_argument(
        "--fixture",
        action="store_true",
        help="Run a tiny fixture-sized experiment for quick checks",
    )
    parser.add_argument("--output-dir", default=None, help="Override output directory")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.fixture:
        config["base_targets"] = 12
        config["bootstrap_samples"] = 20
        base_output_dir = Path(str(config.get("output_dir", DEFAULT_CONFIG["output_dir"])))
        config["output_dir"] = str(base_output_dir.with_name("initial_minimal_fixture"))
    if args.output_dir:
        config["output_dir"] = args.output_dir

    summary = run_initial_experiment(config)
    print(json.dumps(summary, indent=2, sort_keys=True))


def _validate_all(graphs) -> None:
    errors = []
    for graph in graphs:
        graph_errors = validate_graph_record(graph)
        if graph_errors:
            errors.append({graph.example_id: graph_errors})
    if errors:
        raise ValidationError(json.dumps(errors, indent=2))


if __name__ == "__main__":
    main()
