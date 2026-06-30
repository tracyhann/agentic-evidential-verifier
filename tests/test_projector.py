from agentic_ev.data import make_base_graphs
from agentic_ev.schema import EvidenceNode


def test_hashing_text_encoder_is_deterministic_and_versioned():
    from agentic_ev.projector import HashingTextEncoder

    encoder = HashingTextEncoder(dim=32, version="unit-test-v1")

    first = encoder.encode("The same text twice.")
    second = encoder.encode("The same text twice.")

    assert first.values == second.values
    assert first.cache_key == second.cache_key
    assert first.dim == 32
    assert first.encoder_version == "unit-test-v1"


def test_project_node_has_fixed_shapes_and_excludes_forbidden_features():
    from agentic_ev.projector import DEFAULT_PROJECTOR_CONFIG, project_node

    graph = make_base_graphs(count=1, seed=21)[0]
    graph.metadata["perturbation_family"] = "duplicate_x10"
    graph.labels["split"] = "test"
    node = graph.evidence_nodes[0]

    projected = project_node(graph, node)

    assert len(projected.h_target) == DEFAULT_PROJECTOR_CONFIG.text_dim
    assert len(projected.h_evidence) == DEFAULT_PROJECTOR_CONFIG.text_dim
    assert len(projected.z_meta) == DEFAULT_PROJECTOR_CONFIG.meta_dim
    assert len(projected.z_node) == DEFAULT_PROJECTOR_CONFIG.node_dim
    assert "source_dataset" not in projected.metadata_features
    assert "split" not in projected.metadata_features
    assert "perturbation_family" not in projected.metadata_features
    assert projected.metadata_features["node_type"] == "RetrievedEvidence"


def test_missing_metadata_maps_to_unknown_values():
    from agentic_ev.projector import safe_node_metadata

    graph = make_base_graphs(count=1, seed=21)[0]
    node = EvidenceNode(
        node_id="missing_meta",
        node_type="RetrievedEvidence",
        content="A source supports the synthetic claim.",
        stance_label="supports",
    )

    metadata = safe_node_metadata(graph, node)

    assert metadata["source_id"] == "unknown"
    assert metadata["document_id"] == "unknown"
    assert metadata["chunk_id"] == "unknown"
    assert metadata["has_parent_link"] is False


def test_pair_projection_has_fixed_shape_and_dependency_metadata():
    from agentic_ev.projector import DEFAULT_PROJECTOR_CONFIG, project_evidence_pair
    from agentic_ev.stress import generate_stress_graphs

    base = make_base_graphs(count=1, seed=21)[0]
    duplicate_graph = next(
        graph
        for graph in generate_stress_graphs([base], seed=21)
        if graph.perturbation_family == "duplicate_x2"
    )
    left, right = duplicate_graph.evidence_nodes

    projected = project_evidence_pair(duplicate_graph, left, right)

    assert len(projected.z_pair) == DEFAULT_PROJECTOR_CONFIG.pair_dim
    assert projected.metadata_features["same_source"] is True
    assert projected.metadata_features["same_document"] is True
    assert projected.metadata_features["has_parent_link"] is True
    assert projected.metadata_features["dependency_edge_type"] == "exact_duplicate"


def test_supportive_evidence_is_closer_to_target_than_unrelated_text():
    from agentic_ev.projector import HashingTextEncoder, cosine_similarity

    encoder = HashingTextEncoder(dim=64)
    target = encoder.encode("The policy reduced unemployment after the reform.").values
    supportive = encoder.encode(
        "The reform policy reduced unemployment according to the source."
    ).values
    unrelated = encoder.encode(
        "A restaurant inspection discussed kitchen equipment and opening hours."
    ).values

    assert cosine_similarity(target, supportive) > cosine_similarity(target, unrelated)
