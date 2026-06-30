from agentic_ev.data import make_base_graphs
from agentic_ev.schema import (
    EvidenceNode,
    GraphRecord,
    ValidationError,
    graph_from_dict,
    validate_graph_record,
)


def test_base_graph_round_trip_validates():
    graph = make_base_graphs(count=1, seed=7)[0]

    errors = validate_graph_record(graph)

    assert errors == []
    restored = graph_from_dict(graph.to_dict())
    assert restored == graph
    assert restored.target.gold_label == "support"
    assert restored.evidence_nodes[0].stance_label == "supports"


def test_validation_rejects_duplicate_evidence_ids():
    graph = make_base_graphs(count=1, seed=7)[0]
    duplicate = EvidenceNode(
        node_id=graph.evidence_nodes[0].node_id,
        node_type="RetrievedEvidence",
        content="duplicate id",
        source_id="source_b",
        document_id="doc_b",
        chunk_id="chunk_b",
        stance_label="supports",
    )
    invalid = GraphRecord(
        example_id=graph.example_id,
        target=graph.target,
        evidence_nodes=[graph.evidence_nodes[0], duplicate],
        candidate_support_edges=graph.candidate_support_edges,
        provenance_edges=[],
        labels=graph.labels,
        metadata=graph.metadata,
    )

    errors = validate_graph_record(invalid)

    assert any("duplicate evidence node_id" in error for error in errors)


def test_assert_valid_graph_raises_validation_error():
    graph = make_base_graphs(count=1, seed=7)[0]
    bad = graph.to_dict()
    bad["target"]["gold_label"] = "unknown"

    try:
        graph_from_dict(bad, validate=True)
    except ValidationError as exc:
        assert "gold_label" in str(exc)
    else:
        raise AssertionError("expected invalid gold label to raise")
