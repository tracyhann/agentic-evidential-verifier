from agentic_ev.adapters import SyntheticGraphAdapter
from agentic_ev.edl import alpha_from_evidence, probabilities_from_alpha
from agentic_ev.trained_edl import TrainedEDLScorer, train_edl_scorer


def test_trained_edl_scorer_fits_node_stance_labels():
    graphs = SyntheticGraphAdapter(count=24, seed=7).load_base_graphs()

    scorer = train_edl_scorer(graphs, epochs=40, learning_rate=0.4, feature_dim=256)

    correct = 0
    total = 0
    for graph in graphs:
        vectors = scorer.evidence_vectors(graph)
        for node in graph.evidence_nodes:
            probabilities = probabilities_from_alpha(alpha_from_evidence(vectors[node.node_id]))
            predicted = max(probabilities, key=probabilities.get)
            expected = TrainedEDLScorer.state_for_stance(node.stance_label)
            correct += int(predicted == expected)
            total += 1

    assert correct / total >= 0.9
    assert scorer.training_metadata["trained"] is True
    assert scorer.training_metadata["training_examples"] == total


def test_trained_edl_records_are_nonnegative_and_tagged_trained():
    graphs = SyntheticGraphAdapter(count=4, seed=9).load_base_graphs()
    scorer = train_edl_scorer(graphs, epochs=20, learning_rate=0.3, feature_dim=128)

    records = scorer.local_edl_records(graphs)

    assert records
    assert {record["scorer_mode"] for record in records} == {"trained_lightweight"}
    for record in records:
        assert all(value >= 0.0 for value in record["evidence"].values())
        assert abs(sum(record["probabilities"].values()) - 1.0) < 1e-9
