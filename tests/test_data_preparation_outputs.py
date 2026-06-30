import json

from agentic_ev.experiments.initial_minimal import run_initial_experiment
from agentic_ev.io import read_jsonl


def test_initial_run_emits_data_preparation_deliverables(tmp_path):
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

    assert (data_dir / "base_graphs.train.jsonl").exists()
    assert (data_dir / "base_graphs.dev.jsonl").exists()
    assert (data_dir / "base_graphs.test.jsonl").exists()
    assert (data_dir / "schema.graph.json").exists()
    assert (data_dir / "human_audit_sample.jsonl").exists()
    assert (data_dir / "oracle_dependencies.jsonl").exists()
    assert (data_dir / "fusion_results.jsonl").exists()
    assert (data_dir / "baseline_results.jsonl").exists()
    assert (reports_dir / "baseline_access_table.csv").exists()
    assert (reports_dir / "evaluation_acceptance.csv").exists()
    assert (reports_dir / "schema_validation_report.md").exists()
    assert (reports_dir / "data_volume_report.md").exists()
    assert (reports_dir / "projector_diagnostics.md").exists()
    assert (reports_dir / "oracle_dependency_report.md").exists()
    assert (reports_dir / "fusion_report.md").exists()
    assert (reports_dir / "baseline_report.md").exists()
    assert (reports_dir / "evaluation_report.md").exists()

    schema = json.loads((data_dir / "schema.graph.json").read_text(encoding="utf-8"))
    assert schema["title"] == "TargetCenteredGraphRecord"
    assert "target" in schema["required"]
    assert "evidence_nodes" in schema["required"]

    train = read_jsonl(data_dir / "base_graphs.train.jsonl")
    dev = read_jsonl(data_dir / "base_graphs.dev.jsonl")
    test = read_jsonl(data_dir / "base_graphs.test.jsonl")
    assert {graph.labels["split"] for graph in train} == {"train"}
    assert {graph.labels["split"] for graph in dev} == {"dev"}
    assert {graph.labels["split"] for graph in test} == {"test"}

    validation_report = (reports_dir / "schema_validation_report.md").read_text(
        encoding="utf-8"
    )
    volume_report = (reports_dir / "data_volume_report.md").read_text(encoding="utf-8")
    projector_report = (reports_dir / "projector_diagnostics.md").read_text(
        encoding="utf-8"
    )
    oracle_report = (reports_dir / "oracle_dependency_report.md").read_text(
        encoding="utf-8"
    )
    fusion_report = (reports_dir / "fusion_report.md").read_text(encoding="utf-8")
    baseline_report = (reports_dir / "baseline_report.md").read_text(encoding="utf-8")
    evaluation_report = (reports_dir / "evaluation_report.md").read_text(encoding="utf-8")
    assert "100 percent of emitted graphs validate" in validation_report
    assert "Real data pulled: no" in volume_report
    assert "Forbidden features excluded: yes" in projector_report
    assert "Supportive evidence closer than random: yes" in projector_report
    assert "Symmetric matrices: yes" in oracle_report
    assert "Independent conflict preserved: yes" in oracle_report
    assert "Duplicate x10 corrected concentration flat: yes" in fusion_report
    assert "Rare refute retained against duplicate support: yes" in fusion_report
    assert "At least two non-EDL baselines implemented: yes" in baseline_report
    assert "Oracle baseline clearly labeled: yes" in baseline_report
    assert "Corrected duplicate inflation slope at least 80 percent lower than naive: yes" in evaluation_report
    assert "Calibration delta passes via ECE or Brier: yes" in evaluation_report


def test_adapter_hooks_exist_without_claiming_real_data():
    from agentic_ev.adapters import (
        AVeriTeCAdapter,
        FEVERAdapter,
        RAGTruthAdapter,
        RealDataMissingError,
        SyntheticGraphAdapter,
    )

    synthetic = SyntheticGraphAdapter(count=3, seed=3)
    graphs = synthetic.load_base_graphs()

    assert len(graphs) == 3
    assert {graph.metadata["source_dataset"] for graph in graphs} == {
        "synthetic_initial_minimal"
    }

    for adapter_cls in (AVeriTeCAdapter, FEVERAdapter, RAGTruthAdapter):
        try:
            adapter_cls(path="/tmp/not-used").load_base_graphs()
        except RealDataMissingError as exc:
            assert "Real dataset file not found" in str(exc)
        else:
            raise AssertionError(f"{adapter_cls.__name__} should require a real local file")
