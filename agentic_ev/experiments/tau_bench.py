from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

import yaml

from agentic_ev.fusion import LEARNED_FUSION_METHOD, REAL_FUSION_METHODS, fusion_records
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
from agentic_ev.relation_estimator import (
    learned_relation_estimator_report,
    learned_relation_records,
    relation_estimator_metrics,
    train_relation_estimator,
)
from agentic_ev.relation_graph import (
    build_oracle_relation_graph,
    relation_graph_report,
    relation_records,
)
from agentic_ev.schema import GraphRecord, validate_graph_record
from agentic_ev.soft_fusion import (
    SoftFusionOutput,
    soft_fusion_node_weight_records,
    soft_relation_graph_fusion_output,
)
from agentic_ev.tau_bench import load_tau_bench_records
from agentic_ev.tau_bench_adapter import TauBenchAdapter
from agentic_ev.tau_bench_stress import generate_tau_bench_stress_graphs
from agentic_ev.text_encoder import build_text_encoder
from agentic_ev.trained_edl import train_edl_scorer, trained_edl_diagnostics_report

SOFT_FUSION_METHODS = (
    "soft_oracle_relation_graph_edl",
    "soft_learned_relation_graph_edl",
)

DEFAULT_CONFIG = {
    "seed": 20260629,
    "output_dir": "experiments/06-29/outputs/tau_bench_fusion",
    "max_records": None,
    "bootstrap_samples": 200,
    "edl_epochs": 15,
    "edl_learning_rate": 0.25,
    "dependency_epochs": 15,
    "dependency_learning_rate": 0.3,
    "dependency_threshold": 0.5,
    "text_encoder": {"mode": "hashing", "output_dim": 512},
    "fusion_methods": list(REAL_FUSION_METHODS) + list(SOFT_FUSION_METHODS),
}


def run_tau_bench_experiment(config: Dict[str, Any]) -> Dict[str, Any]:
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(config)
    data_cfg = dict(cfg.get("data") or {})
    root = Path(str(data_cfg.get("local_root", "data/raw/tau_bench")))
    domains = data_cfg.get("domains") or ["retail", "airline"]
    trajectory_files = data_cfg.get("trajectory_files") or {}
    output_dir = Path(str(cfg["output_dir"]))
    data_dir = output_dir / "data"
    metrics_dir = output_dir / "metrics"
    plots_dir = output_dir / "plots"
    reports_dir = output_dir / "reports"
    models_dir = output_dir / "models"
    for directory in (data_dir, metrics_dir, plots_dir, reports_dir, models_dir):
        directory.mkdir(parents=True, exist_ok=True)

    records = load_tau_bench_records(
        root,
        domains=domains,
        trajectory_files=trajectory_files,
        limit=cfg.get("max_records"),
    )
    adapter = TauBenchAdapter()
    base_graphs = [adapter.record_to_graph(record) for record in records]
    _assign_splits(base_graphs)
    _validate_all(base_graphs)
    stressed_graphs = generate_tau_bench_stress_graphs(base_graphs)
    _validate_all(stressed_graphs)

    encoder = build_text_encoder(cfg.get("text_encoder"))
    embedding_records = _embedding_records(base_graphs + stressed_graphs, encoder)
    write_dict_jsonl(data_dir / "text_embeddings.jsonl", embedding_records)
    (models_dir / "text_encoder_config.json").write_text(
        json.dumps(
            {
                "encoder_version": encoder.version,
                "output_dim": encoder.dim,
                "config": cfg.get("text_encoder"),
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    train_graphs = [graph for graph in base_graphs if graph.labels.get("split") == "train"]
    if not train_graphs:
        train_graphs = base_graphs
    train_base_ids = {graph.example_id for graph in train_graphs}
    train_stressed = [
        graph
        for graph in stressed_graphs
        if (graph.base_example_id or graph.example_id) in train_base_ids
    ]

    edl_scorer = train_edl_scorer(
        train_stressed,
        epochs=int(cfg["edl_epochs"]),
        learning_rate=float(cfg["edl_learning_rate"]),
    )
    dependency_estimator = train_dependency_estimator(
        train_stressed,
        epochs=int(cfg["dependency_epochs"]),
        learning_rate=float(cfg["dependency_learning_rate"]),
        threshold=float(cfg["dependency_threshold"]),
    )
    relation_estimator = train_relation_estimator(train_stressed, encoder=encoder)

    write_jsonl(data_dir / "base_graphs.jsonl", base_graphs)
    write_jsonl(data_dir / "stress_graphs.jsonl", stressed_graphs)

    local_records = edl_scorer.local_edl_records(stressed_graphs)
    write_dict_jsonl(data_dir / "trained_local_evidence.jsonl", local_records)
    edl_scorer.write(models_dir / "trained_local_edl.json")
    (reports_dir / "trained_local_edl_diagnostics.md").write_text(
        trained_edl_diagnostics_report(local_records, edl_scorer),
        encoding="utf-8",
    )
    evidence_provider = _local_evidence_provider(local_records)

    oracle_records = oracle_dependency_records(stressed_graphs)
    write_dict_jsonl(data_dir / "oracle_dependencies.jsonl", oracle_records)
    (reports_dir / "oracle_dependency_report.md").write_text(
        oracle_dependency_report(oracle_records), encoding="utf-8"
    )

    oracle_relation_records = relation_records(stressed_graphs)
    write_dict_jsonl(data_dir / "oracle_dependency_relations.jsonl", oracle_relation_records)
    (reports_dir / "relation_graph_report.md").write_text(
        relation_graph_report(oracle_relation_records), encoding="utf-8"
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
        learned_dependency_report(learned_pair_records, learned_metrics, dependency_estimator),
        encoding="utf-8",
    )

    learned_relation_pair_records = learned_relation_records(
        stressed_graphs,
        relation_estimator,
        encoder=encoder,
    )
    learned_relation_metrics = relation_estimator_metrics(learned_relation_pair_records)
    write_dict_jsonl(
        data_dir / "learned_dependency_relation_pairs.jsonl",
        learned_relation_pair_records,
    )
    write_rows_csv(
        reports_dir / "learned_relation_estimator_metrics.csv",
        learned_relation_metrics,
    )
    relation_estimator.write(models_dir / "trained_relation_estimator.json")
    (reports_dir / "learned_relation_estimator_report.md").write_text(
        learned_relation_estimator_report(
            learned_relation_pair_records,
            learned_relation_metrics,
            relation_estimator,
        ),
        encoding="utf-8",
    )

    methods = tuple(cfg.get("fusion_methods") or DEFAULT_CONFIG["fusion_methods"])
    fusion_output_records, soft_outputs = _fusion_records(
        stressed_graphs,
        methods=methods,
        evidence_provider=evidence_provider,
        dependency_estimator=dependency_estimator,
        relation_estimator=relation_estimator,
        encoder=encoder,
    )
    write_dict_jsonl(data_dir / "fusion_results.jsonl", fusion_output_records)
    write_dict_jsonl(
        data_dir / "soft_fusion_node_weights.jsonl",
        soft_fusion_node_weight_records(stressed_graphs, soft_outputs),
    )

    result_rows = evaluate_graphs(
        stressed_graphs,
        methods=methods,
        evidence_provider=evidence_provider,
        precomputed_fusion_records=fusion_output_records,
    )
    summary_rows = summarize_metrics(result_rows)
    summary_by_split_rows = summarize_metrics_by_split(result_rows)
    write_rows_csv(metrics_dir / "per_graph_results.csv", result_rows)
    write_rows_csv(metrics_dir / "summary.csv", summary_rows)
    write_rows_csv(metrics_dir / "summary_by_split.csv", summary_by_split_rows)
    write_rows_csv(metrics_dir / "summary_by_domain.csv", _summary_by_domain(result_rows))
    (metrics_dir / "summary.json").write_text(
        json.dumps(summary_rows, indent=2, sort_keys=True), encoding="utf-8"
    )
    plot_paths = emit_required_plots(
        result_rows,
        plots_dir,
        methods=methods,
        bootstrap_samples=int(cfg["bootstrap_samples"]),
        seed=int(cfg["seed"]),
    )

    (reports_dir / "data_volume_report.md").write_text(
        _data_volume_report(base_graphs, stressed_graphs), encoding="utf-8"
    )
    (reports_dir / "tau_bench_graph_construction_report.md").write_text(
        _graph_construction_report(base_graphs), encoding="utf-8"
    )
    (reports_dir / "fusion_report.md").write_text(
        _fusion_report(summary_rows), encoding="utf-8"
    )
    (reports_dir / "evaluation_report.md").write_text(
        _evaluation_report(summary_rows), encoding="utf-8"
    )

    run_summary = {
        "data_mode": "tau_bench_local_files",
        "base_graphs": len(base_graphs),
        "stressed_graphs": len(stressed_graphs),
        "trained_local_edl": True,
        "trained_dependency_estimator": True,
        "trained_relation_estimator": True,
        "text_encoder": encoder.version,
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
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Tau-Bench evidence fusion experiment.")
    parser.add_argument("--config", default="experiments/06-29/configs/tau_bench_fusion.yaml")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.output_dir:
        config["output_dir"] = args.output_dir
    summary = run_tau_bench_experiment(config)
    print(json.dumps(summary, indent=2, sort_keys=True))


def _fusion_records(
    graphs: List[GraphRecord],
    *,
    methods: tuple[str, ...],
    evidence_provider,
    dependency_estimator,
    relation_estimator,
    encoder,
) -> tuple[List[dict], Dict[tuple[str, str], SoftFusionOutput]]:
    hard_methods = tuple(method for method in methods if method in REAL_FUSION_METHODS)
    learned_dependency_provider = _cached_learned_dependency_provider(dependency_estimator)
    records = []
    if hard_methods:
        records.extend(
            fusion_records(
                graphs,
                methods=hard_methods,
                evidence_provider=evidence_provider,
                learned_dependency_provider=learned_dependency_provider
                if LEARNED_FUSION_METHOD in hard_methods
                else None,
            )
        )
    soft_outputs: Dict[tuple[str, str], SoftFusionOutput] = {}
    for graph in graphs:
        graph_key = graph.perturbation_id or graph.example_id
        evidence_vectors = evidence_provider(graph)
        for method in methods:
            if method not in SOFT_FUSION_METHODS:
                continue
            relation_graph = (
                build_oracle_relation_graph(graph)
                if method == "soft_oracle_relation_graph_edl"
                else relation_estimator.predict_relation_graph(graph, encoder=encoder)
            )
            output = soft_relation_graph_fusion_output(
                graph,
                evidence_vectors,
                relation_graph,
                method=method,
            )
            soft_outputs[(graph_key, method)] = output
            result = output.result
            records.append(
                {
                    "base_example_id": graph.base_example_id or graph.example_id,
                    "perturbation_id": graph_key,
                    "perturbation_family": graph.perturbation_family or "base",
                    "method": method,
                    "alpha": dict(result.alpha),
                    "probabilities": dict(result.probabilities),
                    "concentration": result.concentration,
                    "vacuity": result.vacuity,
                    "inflation_gap_vs_naive": 0.0,
                    "support_probability": result.probabilities["support"],
                    "refute_probability": result.probabilities["refute"],
                    "conflict_probability": result.probabilities["conflict"],
                    "effective_independent_count": result.effective_independent_count,
                    "has_independent_conflict": result.has_independent_conflict,
                }
            )
    naive_by_graph = {
        str(record["perturbation_id"]): float(record["concentration"])
        for record in records
        if record["method"] == "naive_edl_sum"
    }
    for record in records:
        naive = naive_by_graph.get(str(record["perturbation_id"]))
        if naive is not None:
            record["inflation_gap_vs_naive"] = naive - float(record["concentration"])
    return records, soft_outputs


def _cached_learned_dependency_provider(dependency_estimator):
    cache = {}

    def provider(graph: GraphRecord):
        key = graph.perturbation_id or graph.example_id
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
        return evidence_by_graph[graph_key]

    return provider


def _embedding_records(graphs: Iterable[GraphRecord], encoder) -> List[dict]:
    seen = set()
    items = []
    for graph in graphs:
        for text_id, text in [(graph.target.target_id, graph.target.content)] + [
            (node.node_id, node.content) for node in graph.evidence_nodes
        ]:
            key = (encoder.version, " ".join(str(text).lower().split()))
            if key in seen:
                continue
            seen.add(key)
            items.append((text_id, text))
    encoded_values = encoder.encode_many([text for _, text in items])
    rows = []
    for (text_id, _text), encoded in zip(items, encoded_values):
        rows.append(
            {
                "text_id": text_id,
                "cache_key": encoded.cache_key,
                "dim": encoded.dim,
                "encoder_version": encoded.encoder_version,
                "values": encoded.values,
            }
        )
    return rows


def _assign_splits(graphs: List[GraphRecord]) -> None:
    for index, graph in enumerate(graphs):
        split = "train" if index % 5 < 3 else "dev" if index % 5 == 3 else "test"
        graph.labels["split"] = split


def _validate_all(graphs: List[GraphRecord]) -> None:
    errors = []
    for graph in graphs:
        graph_errors = validate_graph_record(graph)
        if graph_errors:
            errors.append({graph.example_id: graph_errors})
    if errors:
        raise ValueError(json.dumps(errors, indent=2))


def _summary_by_domain(rows: List[dict]) -> List[dict]:
    output = []
    for domain in sorted({str(row["base_example_id"]).split("-")[1] for row in rows}):
        domain_rows = [
            row
            for row in rows
            if str(row["base_example_id"]).startswith(f"tau-{domain}-")
        ]
        for summary in summarize_metrics(domain_rows):
            output.append({"domain": domain, **summary})
    return output


def _data_volume_report(base_graphs: List[GraphRecord], stressed_graphs: List[GraphRecord]) -> str:
    return "\n".join(
        [
            "# Tau-Bench Data Volume Report",
            "",
            f"Base graphs: {len(base_graphs)}",
            f"Stressed graphs: {len(stressed_graphs)}",
            "",
        ]
    )


def _graph_construction_report(base_graphs: List[GraphRecord]) -> str:
    node_count = sum(len(graph.evidence_nodes) for graph in base_graphs)
    return "\n".join(
        [
            "# Tau-Bench Graph Construction Report",
            "",
            f"Graphs: {len(base_graphs)}",
            f"Evidence nodes: {node_count}",
            "",
        ]
    )


def _fusion_report(summary_rows: List[dict]) -> str:
    lines = ["# Tau-Bench Fusion Report", ""]
    for row in summary_rows:
        lines.append(
            f"- {row['method']}: inflation_slope={row['evidence_inflation_slope']}, "
            f"copy_error={row['copy_invariance_error']}"
        )
    lines.append("")
    return "\n".join(lines)


def _evaluation_report(summary_rows: List[dict]) -> str:
    lines = ["# Tau-Bench Evaluation Report", ""]
    for row in summary_rows:
        lines.append(
            f"- {row['method']}: Brier={row['brier_score']}, ECE={row['ece']}, NLL={row['nll']}"
        )
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
