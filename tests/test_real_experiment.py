import json

import pytest

from agentic_ev.experiments.real import RealExperimentConfigError, run_real_experiment
from agentic_ev.data import make_base_graphs
from agentic_ev.stress import generate_stress_graphs


def _write_jsonl(path, rows):
    path.write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n",
        encoding="utf-8",
    )


def test_real_experiment_refuses_to_silently_use_synthetic_data(tmp_path):
    with pytest.raises(RealExperimentConfigError, match="at least one real dataset"):
        run_real_experiment({"output_dir": str(tmp_path / "out"), "datasets": []})


def test_real_experiment_runs_on_real_shaped_fixture_files(tmp_path):
    fever_path = tmp_path / "fever.jsonl"
    averitec_path = tmp_path / "averitec.jsonl"
    ragtruth_path = tmp_path / "ragtruth.jsonl"
    _write_jsonl(
        fever_path,
        [
            {
                "id": 1,
                "claim": "Water freezes at 0 degrees Celsius.",
                "label": "SUPPORTS",
                "evidence_text": "At standard pressure, water freezes at 0 degrees Celsius.",
            },
            {
                "id": 2,
                "claim": "The Pacific Ocean is smaller than Lake Tahoe.",
                "label": "REFUTES",
                "evidence_text": "The Pacific Ocean is Earth's largest ocean.",
            },
        ],
    )
    _write_jsonl(
        averitec_path,
        [
            {
                "claim_id": "av-1",
                "claim": "A solar project opened in 2023.",
                "label": "Supported",
                "questions": [
                    {
                        "question": "When did it open?",
                        "answers": [{"answer": "The solar project opened in 2023."}],
                    }
                ],
            }
        ],
    )
    _write_jsonl(
        ragtruth_path,
        [
            {
                "id": "rt-1",
                "response": "The report says revenue doubled.",
                "documents": ["The report says revenue rose by 5 percent."],
                "hallucination": True,
            }
        ],
    )

    output_dir = tmp_path / "real_fixture"
    summary = run_real_experiment(
        {
            "seed": 13,
            "output_dir": str(output_dir),
            "max_base_targets": 4,
            "edl_epochs": 25,
            "dependency_epochs": 25,
            "bootstrap_samples": 5,
            "datasets": [
                {"name": "fever", "path": str(fever_path), "split": "train"},
                {"name": "averitec", "path": str(averitec_path), "split": "dev"},
                {"name": "ragtruth", "path": str(ragtruth_path), "split": "test"},
            ],
        }
    )

    assert summary["data_mode"] == "real_local_files"
    assert summary["synthetic_fallback_used"] is False
    assert summary["trained_local_edl"] is True
    assert summary["trained_dependency_estimator"] is True
    assert summary["base_graphs"] == 4
    assert summary["stressed_graphs"] == 48
    assert (output_dir / "data" / "base_graphs.jsonl").exists()
    assert (output_dir / "data" / "stress_graphs.train.jsonl").exists()
    assert (output_dir / "data" / "stress_graphs.dev.jsonl").exists()
    assert (output_dir / "data" / "stress_graphs.test.jsonl").exists()
    assert (output_dir / "data" / "trained_local_evidence.jsonl").exists()
    assert (output_dir / "data" / "learned_dependency_estimator_pairs.jsonl").exists()
    assert (output_dir / "metrics" / "summary.csv").exists()
    assert (output_dir / "metrics" / "summary_by_split.csv").exists()
    assert (output_dir / "metrics" / "summary.train.csv").exists()
    assert (output_dir / "metrics" / "summary.dev.csv").exists()
    assert (output_dir / "metrics" / "summary.test.csv").exists()
    per_graph = (output_dir / "metrics" / "per_graph_results.csv").read_text(
        encoding="utf-8"
    )
    assert "split," in per_graph.splitlines()[0]
    report = (output_dir / "reports" / "real_experiment_report.md").read_text(
        encoding="utf-8"
    )
    assert "Synthetic fallback used: no" in report
    assert "Trained local EDL scorer: yes" in report
    assert "Trained dependency estimator: yes" in report


def test_training_stressed_graph_selection_is_by_base_target_split():
    from agentic_ev.experiments.real import _training_stressed_graphs

    base_graphs = make_base_graphs(count=9, seed=17)
    stressed_graphs = generate_stress_graphs(base_graphs, seed=17)

    selected = _training_stressed_graphs(base_graphs, stressed_graphs)
    train_base_ids = {
        graph.example_id for graph in base_graphs if graph.labels["split"] == "train"
    }

    assert {graph.base_example_id for graph in selected} == train_base_ids
    assert len(selected) == len(train_base_ids) * 12


def test_learned_dependency_provider_caches_by_graph_id():
    from agentic_ev.experiments.real import _cached_learned_dependency_provider
    from agentic_ev.learned_dependency import train_dependency_estimator

    base_graphs = make_base_graphs(count=3, seed=23)
    stressed_graphs = generate_stress_graphs(base_graphs, seed=23)
    estimator = train_dependency_estimator(stressed_graphs, epochs=1)
    provider = _cached_learned_dependency_provider(estimator)

    first = provider(stressed_graphs[0])
    second = provider(stressed_graphs[0])

    assert first is second


def test_local_evidence_provider_uses_scored_records_by_perturbation_id():
    from agentic_ev.experiments.real import _local_evidence_provider

    graph = generate_stress_graphs(make_base_graphs(count=1, seed=29), seed=29)[0]
    node_id = graph.evidence_nodes[0].node_id
    evidence = {
        "support": 5.0,
        "refute": 1.0,
        "insufficient": 0.5,
        "conflict": 0.0,
    }
    provider = _local_evidence_provider(
        [
            {
                "perturbation_id": graph.perturbation_id,
                "node_id": node_id,
                "evidence": evidence,
            }
        ]
    )

    assert provider(graph) == {node_id: evidence}
