import json
import math

from agentic_ev.data import make_base_graphs
from agentic_ev.experiments.initial_minimal import run_initial_experiment
from agentic_ev.schema import STATES
from agentic_ev.stress import generate_stress_graphs


def test_local_edl_records_include_evidence_alpha_probabilities_and_vacuity():
    from agentic_ev.edl import local_edl_records_for_graph

    graph = generate_stress_graphs(make_base_graphs(count=1, seed=31), seed=31)[0]

    records = local_edl_records_for_graph(graph)

    assert len(records) == len(graph.evidence_nodes)
    record = records[0]
    assert record["base_example_id"] == graph.base_example_id
    assert record["perturbation_family"] == graph.perturbation_family
    assert set(record["evidence"]) == set(STATES)
    assert set(record["alpha"]) == set(STATES)
    assert set(record["probabilities"]) == set(STATES)
    assert all(record["evidence"][state] >= 0 for state in STATES)
    assert all(record["alpha"][state] == 1.0 + record["evidence"][state] for state in STATES)
    assert math.isclose(sum(record["probabilities"].values()), 1.0)
    assert record["concentration"] == sum(record["alpha"].values())
    assert record["vacuity"] == len(STATES) / record["concentration"]
    assert record["scorer_mode"] == "gold_synthetic"


def test_local_edl_diagnostics_report_states_mode_and_validation():
    from agentic_ev.edl import local_edl_diagnostics_report, local_edl_records

    graphs = generate_stress_graphs(make_base_graphs(count=2, seed=31), seed=31)
    records = local_edl_records(graphs)

    report = local_edl_diagnostics_report(records)

    assert "Scorer mode: gold_synthetic" in report
    assert "Nonnegative evidence: yes" in report
    assert "Finite alpha: yes" in report
    assert "Probability simplex valid: yes" in report
    assert "Real encoder trained: no" in report


def test_initial_run_emits_local_edl_artifacts(tmp_path):
    output_dir = tmp_path / "initial"

    run_initial_experiment(
        {
            "base_targets": 12,
            "output_dir": str(output_dir),
            "bootstrap_samples": 5,
        }
    )

    local_path = output_dir / "data" / "local_evidence.jsonl"
    report_path = output_dir / "reports" / "local_edl_diagnostics.md"

    assert local_path.exists()
    assert report_path.exists()

    first = json.loads(local_path.read_text(encoding="utf-8").splitlines()[0])
    assert first["scorer_mode"] == "gold_synthetic"
    assert set(first["evidence"]) == set(STATES)
    assert "Nonnegative evidence: yes" in report_path.read_text(encoding="utf-8")
