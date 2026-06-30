from pathlib import Path


FIXTURE_ROOT = Path("tests/fixtures/tau_bench")


def _base_graph():
    from agentic_ev.tau_bench import load_tau_bench_records
    from agentic_ev.tau_bench_adapter import TauBenchAdapter

    return TauBenchAdapter().record_to_graph(
        load_tau_bench_records(FIXTURE_ROOT, domains=["retail"])[0]
    )


def _graphs_by_family():
    from agentic_ev.tau_bench_stress import generate_tau_bench_stress_graphs

    return {
        graph.perturbation_family: graph
        for graph in generate_tau_bench_stress_graphs([_base_graph()])
    }


def test_soft_relation_fusion_is_flat_for_duplicate_tool_results():
    from agentic_ev.edl import synthetic_evidence_vectors
    from agentic_ev.relation_graph import build_oracle_relation_graph
    from agentic_ev.soft_fusion import soft_relation_graph_fuse

    graphs = _graphs_by_family()
    clean = graphs["clean_trace"]
    duplicate = graphs["duplicate_tool_result_x10"]

    clean_result = soft_relation_graph_fuse(
        clean,
        synthetic_evidence_vectors(clean),
        build_oracle_relation_graph(clean),
        method="soft_oracle_relation_graph_edl",
    )
    duplicate_result = soft_relation_graph_fuse(
        duplicate,
        synthetic_evidence_vectors(duplicate),
        build_oracle_relation_graph(duplicate),
        method="soft_oracle_relation_graph_edl",
    )

    assert abs(clean_result.concentration - duplicate_result.concentration) < 1e-9


def test_soft_relation_fusion_preserves_independent_validator_refute():
    from agentic_ev.edl import synthetic_evidence_vectors
    from agentic_ev.relation_graph import build_oracle_relation_graph
    from agentic_ev.soft_fusion import soft_relation_graph_fuse

    graph = _graphs_by_family()["duplicate_success_plus_validator_failure"]

    result = soft_relation_graph_fuse(
        graph,
        synthetic_evidence_vectors(graph),
        build_oracle_relation_graph(graph),
        method="soft_oracle_relation_graph_edl",
    )

    assert result.probabilities["refute"] + result.probabilities["conflict"] > 0.25
    assert result.has_independent_conflict is True
