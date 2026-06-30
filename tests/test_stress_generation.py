from agentic_ev.data import make_base_graphs
from agentic_ev.schema import validate_graph_record
from agentic_ev.stress import PERTURBATION_FAMILIES, generate_stress_graphs


def test_stress_generator_emits_all_required_families_for_each_base():
    base_graph = make_base_graphs(count=1, seed=11)[0]

    stressed = generate_stress_graphs([base_graph], seed=11)
    families = {graph.perturbation_family for graph in stressed}

    assert families == set(PERTURBATION_FAMILIES)
    assert len(stressed) == len(PERTURBATION_FAMILIES)
    assert all(validate_graph_record(graph) == [] for graph in stressed)


def test_duplicate_x5_uses_exact_content_copies_and_lineage():
    base_graph = make_base_graphs(count=1, seed=11)[0]

    duplicate = next(
        graph
        for graph in generate_stress_graphs([base_graph], seed=11)
        if graph.perturbation_family == "duplicate_x5"
    )

    assert duplicate.metadata["duplicate_count"] == 5
    assert len(duplicate.evidence_nodes) == 5
    assert len({node.content for node in duplicate.evidence_nodes}) == 1
    assert all(
        node.metadata.get("parent_node_id") == duplicate.evidence_nodes[0].node_id
        for node in duplicate.evidence_nodes[1:]
    )
    assert any(edge.edge_type == "exact_duplicate" for edge in duplicate.provenance_edges)


def test_conflict_stress_has_duplicate_supports_and_independent_refute():
    base_graph = make_base_graphs(count=1, seed=11)[0]

    conflict = next(
        graph
        for graph in generate_stress_graphs([base_graph], seed=11)
        if graph.perturbation_family == "duplicate_support_plus_rare_refute"
    )
    stances = {node.stance_label for node in conflict.evidence_nodes}
    source_ids = {node.source_id for node in conflict.evidence_nodes}

    assert "supports" in stances
    assert "refutes" in stances
    assert conflict.metadata["expected_mass_behavior"] == "conflict_preserve"
    assert conflict.metadata["duplicate_support_count"] in {1, 2, 5, 10}
    assert len(source_ids) >= 2
