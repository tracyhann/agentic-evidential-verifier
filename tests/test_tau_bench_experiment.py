from pathlib import Path

import yaml


FIXTURE_ROOT = Path("tests/fixtures/tau_bench")


def test_tau_bench_fixture_experiment_writes_outputs(tmp_path):
    from agentic_ev.experiments.tau_bench import run_tau_bench_experiment

    config = yaml.safe_load(
        Path("experiments/06-29/configs/tau_bench_fusion.yaml").read_text(
            encoding="utf-8"
        )
    )
    config["data"]["local_root"] = str(FIXTURE_ROOT)
    config["data"]["domains"] = ["retail"]
    config["data"]["trajectory_files"] = {
        "retail": "historical_trajectories.json",
    }
    config["output_dir"] = str(tmp_path / "tau_bench_fusion")
    config["max_records"] = 2
    config["text_encoder"] = {"mode": "hashing", "output_dim": 512}
    config["bootstrap_samples"] = 5

    summary = run_tau_bench_experiment(config)

    output_dir = Path(summary["output_dir"])
    assert summary["base_graphs"] == 2
    assert summary["stressed_graphs"] > 0
    assert summary["trained_relation_estimator"] is True
    assert (output_dir / "data/base_graphs.jsonl").exists()
    assert (output_dir / "data/oracle_dependency_relations.jsonl").exists()
    assert (output_dir / "data/soft_fusion_node_weights.jsonl").exists()
    assert (output_dir / "metrics/summary.csv").exists()
    assert (output_dir / "plots/duplicate_count_vs_concentration.png").exists()
