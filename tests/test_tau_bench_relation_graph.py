from pathlib import Path


FIXTURE_ROOT = Path("tests/fixtures/tau_bench")


def _fixture_graph():
    from agentic_ev.tau_bench import load_tau_bench_records
    from agentic_ev.tau_bench_adapter import TauBenchAdapter

    return TauBenchAdapter().record_to_graph(
        load_tau_bench_records(FIXTURE_ROOT, domains=["retail"])[0]
    )


def test_relation_graph_allows_multi_parent_summary_nodes():
    from agentic_ev.relation_graph import build_oracle_relation_graph
    from agentic_ev.tau_bench_stress import generate_tau_bench_stress_graphs

    graph = next(
        stressed
        for stressed in generate_tau_bench_stress_graphs([_fixture_graph()])
        if stressed.perturbation_family == "multi_parent_agent_summary"
    )

    relation_graph = build_oracle_relation_graph(graph)
    summary = next(
        node for node in graph.evidence_nodes if node.node_id.endswith("_multi_parent_summary")
    )
    parents = relation_graph.parents_by_child(summary.node_id)

    assert len(parents) >= 2
    assert all(parent.redundancy_score > 0.0 for parent in parents)


def test_relation_graph_marks_duplicates_redundant_but_validator_conflict_independent():
    from agentic_ev.relation_graph import build_oracle_relation_graph
    from agentic_ev.tau_bench_stress import generate_tau_bench_stress_graphs

    graph = next(
        stressed
        for stressed in generate_tau_bench_stress_graphs([_fixture_graph()])
        if stressed.perturbation_family == "duplicate_success_plus_validator_failure"
    )

    relation_graph = build_oracle_relation_graph(graph)
    assert any(
        relation.label == "exact_duplicate" and relation.redundancy_score == 1.0
        for relation in relation_graph.relations
    )
    assert any(
        relation.label == "independent_conflict"
        and relation.independent_conflict_score == 1.0
        for relation in relation_graph.relations
    )
