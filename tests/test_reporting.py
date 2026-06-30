from agentic_ev.data import make_base_graphs
from agentic_ev.metrics import evaluate_graphs, summarize_metrics
from agentic_ev.stress import generate_stress_graphs


def _fixture_inputs():
    base_graphs = make_base_graphs(count=30, seed=61)
    stressed_graphs = generate_stress_graphs(base_graphs, seed=61)
    summary_rows = summarize_metrics(evaluate_graphs(stressed_graphs))
    return base_graphs, stressed_graphs, summary_rows


def test_reporting_tables_cover_required_09_tables():
    from agentic_ev.reporting import (
        ablation_table_rows,
        dataset_stress_summary_rows,
        main_metrics_table_rows,
    )

    base_graphs, stressed_graphs, summary_rows = _fixture_inputs()

    dataset_rows = dataset_stress_summary_rows(base_graphs, stressed_graphs)
    metrics_rows = main_metrics_table_rows(summary_rows)
    ablation_rows = ablation_table_rows(summary_rows)

    assert any(row["section"] == "base_split" and row["name"] == "train" for row in dataset_rows)
    assert any(row["section"] == "stress_family" and row["name"] == "duplicate_x10" for row in dataset_rows)
    assert any(row["method"] == "oracle_provenance_corrected_edl" for row in metrics_rows)
    assert any(row["method"] == "semantic_dedup" for row in ablation_rows)
    assert {
        "copy_invariance_error",
        "evidence_inflation_slope",
        "independent_evidence_slope",
        "conflict_preservation_rate",
        "ece",
        "brier_score",
    }.issubset(metrics_rows[0].keys())


def test_reporting_narrative_and_failure_analysis_are_guardrailed():
    from agentic_ev.reporting import (
        failure_analysis_markdown,
        method_diagram_markdown,
        result_narrative_markdown,
    )

    _, _, summary_rows = _fixture_inputs()

    narrative = result_narrative_markdown(summary_rows)
    failures = failure_analysis_markdown(summary_rows)
    diagram = method_diagram_markdown()

    assert "does not prove full long-horizon trace verification" in narrative
    assert "synthetic oracle-fusion mechanism demo" in narrative
    assert "ECE worsened" in failures
    assert "Oracle dependency labels" in failures
    assert "target-centered graph" in diagram
    assert "oracle communities" in diagram


def test_initial_run_emits_reporting_package(tmp_path):
    from agentic_ev.experiments.initial_minimal import run_initial_experiment

    output_dir = tmp_path / "initial"

    run_initial_experiment(
        {
            "base_targets": 12,
            "output_dir": str(output_dir),
            "bootstrap_samples": 5,
        }
    )

    reports_dir = output_dir / "reports"
    for name in (
        "result_narrative.md",
        "dataset_stress_summary.csv",
        "main_metrics_table.csv",
        "ablation_table.csv",
        "failure_analysis.md",
        "method_diagram.md",
        "reproducibility_checklist.md",
    ):
        assert (reports_dir / name).exists()

    narrative = (reports_dir / "result_narrative.md").read_text(encoding="utf-8")
    failure_analysis = (reports_dir / "failure_analysis.md").read_text(encoding="utf-8")
    checklist = (reports_dir / "reproducibility_checklist.md").read_text(encoding="utf-8")

    assert "synthetic oracle-fusion mechanism demo" in narrative
    assert "does not prove full long-horizon trace verification" in narrative
    assert "ECE worsened" in failure_analysis
    assert "Dataset versions: synthetic_initial_minimal" in checklist
