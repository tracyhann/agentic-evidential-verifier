from agentic_ev.data import make_base_graphs
from agentic_ev.oracle import build_oracle_dependencies
from agentic_ev.stress import generate_stress_graphs


def _stress_family(family: str):
    base_graph = make_base_graphs(count=1, seed=13)[0]
    return next(
        graph
        for graph in generate_stress_graphs([base_graph], seed=13)
        if graph.perturbation_family == family
    )


def test_exact_duplicates_share_one_oracle_community():
    graph = _stress_family("duplicate_x10")

    oracle = build_oracle_dependencies(graph)

    assert len(oracle.communities) == 1
    assert oracle.effective_independent_count == 1
    assert oracle.dependency_matrix[0][1] == 1.0
    assert oracle.dependency_types[("e0_0", "e0_0_dup1")] == "exact_duplicate"


def test_independent_refute_is_preserved_as_conflict():
    graph = _stress_family("independent_refute")

    oracle = build_oracle_dependencies(graph)

    assert len(oracle.communities) == 2
    assert oracle.effective_independent_count == 2
    assert oracle.has_independent_conflict is True
    assert {
        oracle.dependency_types[("e0_0", "e0_0_independent_refute")]
    } == {"independent_conflict"}


def test_same_source_chunks_are_grouped_but_labeled_separately():
    graph = _stress_family("same_source_chunks")

    oracle = build_oracle_dependencies(graph)

    assert len(oracle.communities) == 1
    assert oracle.dependency_matrix[0][1] == 0.6
    assert oracle.dependency_types[("e0_0", "e0_0_same_source_chunk1")] == "same_source"


def test_oracle_dependency_record_is_json_serializable_and_complete():
    from agentic_ev.oracle import oracle_dependency_record

    graph = _stress_family("independent_refute")

    record = oracle_dependency_record(graph)

    assert record["base_example_id"] == graph.base_example_id
    assert record["perturbation_family"] == "independent_refute"
    assert record["node_ids"] == ["e0_0", "e0_0_independent_refute"]
    assert record["dependency_matrix"] == [[1.0, 0.0], [0.0, 1.0]]
    assert record["dependency_pairs"][0]["dependency_type"] == "independent_conflict"
    assert record["communities"] == [["e0_0"], ["e0_0_independent_refute"]]
    assert record["effective_independent_count"] == 2
    assert record["has_independent_conflict"] is True


def test_oracle_dependency_report_checks_core_invariants():
    from agentic_ev.oracle import oracle_dependency_records, oracle_dependency_report

    base_graphs = make_base_graphs(count=2, seed=13)
    graphs = generate_stress_graphs(base_graphs, seed=13)

    records = oracle_dependency_records(graphs)
    report = oracle_dependency_report(records)

    assert len(records) == len(graphs)
    assert "Symmetric matrices: yes" in report
    assert "Diagonal convention D_ii = 1.0: yes" in report
    assert "Duplicate grouping: yes" in report
    assert "Independent conflict preserved: yes" in report
