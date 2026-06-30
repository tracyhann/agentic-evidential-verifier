from agentic_ev.data import make_base_graphs
from agentic_ev.stress import generate_stress_graphs


def _stress_graph(family: str):
    return next(
        graph
        for graph in generate_stress_graphs(make_base_graphs(count=1, seed=71), seed=71)
        if graph.perturbation_family == family
    )


def test_rule_dependency_pair_record_predicts_duplicate_without_forbidden_features():
    from agentic_ev.dependency_estimator import rule_dependency_pair_record

    graph = _stress_graph("duplicate_x2")
    left, right = graph.evidence_nodes

    record = rule_dependency_pair_record(graph, left, right)

    assert record["estimator"] == "rule_full"
    assert record["predicted_dependency_type"] == "exact_duplicate"
    assert record["predicted_dependency_score"] == 1.0
    assert record["predicted_same_community"] is True
    assert record["oracle_dependency_type"] == "exact_duplicate"
    assert record["oracle_same_community"] is True
    assert record["uses_forbidden_features"] is False
    assert "perturbation_family" not in record["input_features"]
    assert "source_dataset" not in record["input_features"]


def test_dependency_estimator_metrics_report_core_scores():
    from agentic_ev.dependency_estimator import (
        dependency_estimator_metrics,
        dependency_estimator_records,
    )

    graphs = generate_stress_graphs(make_base_graphs(count=12, seed=71), seed=71)
    records = dependency_estimator_records(graphs)
    metrics = dependency_estimator_metrics(records)
    by_group = {row["group"]: row for row in metrics}

    assert "all" in by_group
    assert "held_out_families" in by_group
    assert by_group["all"]["dependency_type_macro_f1"] >= 0.9
    assert by_group["all"]["dependency_score_mae"] <= 0.05
    assert by_group["all"]["same_community_f1"] >= 0.9
    assert by_group["all"]["independent_conflict_recall"] >= 0.9
    assert by_group["held_out_families"]["pair_count"] > 0


def test_dependency_estimator_report_is_truthful_about_no_trained_model():
    from agentic_ev.dependency_estimator import (
        dependency_estimator_metrics,
        dependency_estimator_records,
        dependency_estimator_report,
    )

    graphs = generate_stress_graphs(make_base_graphs(count=12, seed=71), seed=71)
    records = dependency_estimator_records(graphs)
    metrics = dependency_estimator_metrics(records)

    report = dependency_estimator_report(records, metrics)

    assert "Rule baseline exists: yes" in report
    assert "Held-out perturbation performance reported: yes" in report
    assert "Conflict recall tracked: yes" in report
    assert "Oracle gap reported: yes" in report
    assert "Trained learned model: no" in report


def test_initial_run_emits_dependency_estimator_artifacts(tmp_path):
    from agentic_ev.experiments.initial_minimal import run_initial_experiment

    output_dir = tmp_path / "initial"

    run_initial_experiment(
        {
            "base_targets": 12,
            "output_dir": str(output_dir),
            "bootstrap_samples": 5,
        }
    )

    data_dir = output_dir / "data"
    reports_dir = output_dir / "reports"

    assert (data_dir / "dependency_estimator_pairs.jsonl").exists()
    assert (reports_dir / "dependency_estimator_metrics.csv").exists()
    assert (reports_dir / "dependency_estimator_report.md").exists()

    report = (reports_dir / "dependency_estimator_report.md").read_text(encoding="utf-8")
    assert "Rule baseline exists: yes" in report
    assert "Trained learned model: no" in report
