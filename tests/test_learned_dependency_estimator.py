from agentic_ev.adapters import SyntheticGraphAdapter
from agentic_ev.learned_dependency import (
    build_learned_dependency_result,
    learned_dependency_pair_records,
    train_dependency_estimator,
)
from agentic_ev.stress import generate_stress_graphs


def test_trained_dependency_estimator_learns_stressed_grouping():
    base_graphs = SyntheticGraphAdapter(count=18, seed=5).load_base_graphs()
    stressed = generate_stress_graphs(base_graphs, seed=5)

    estimator = train_dependency_estimator(stressed, epochs=35, learning_rate=0.5)
    records = learned_dependency_pair_records(stressed, estimator)

    assert estimator.training_metadata["trained"] is True
    assert estimator.training_metadata["training_pairs"] > 0
    assert records
    assert all(record["estimator"] == "trained_lightweight" for record in records)

    same_community = [
        record
        for record in records
        if record["oracle_same_community"] and record["perturbation_family"] != "clean_single"
    ]
    independent = [
        record
        for record in records
        if not record["oracle_same_community"]
        and record["perturbation_family"] in {"independent_support", "independent_refute"}
    ]
    assert same_community
    assert independent
    assert sum(record["predicted_same_community"] for record in same_community) / len(same_community) >= 0.8
    assert sum(not record["predicted_same_community"] for record in independent) / len(independent) >= 0.8


def test_learned_dependency_result_builds_communities_without_oracle_labels():
    base_graphs = SyntheticGraphAdapter(count=8, seed=12).load_base_graphs()
    stressed = generate_stress_graphs(base_graphs, seed=12)
    duplicate = next(graph for graph in stressed if graph.perturbation_family == "duplicate_x5")
    estimator = train_dependency_estimator(stressed, epochs=30, learning_rate=0.4)

    result = build_learned_dependency_result(duplicate, estimator, threshold=0.5)

    assert result.effective_independent_count == 1
    assert len(result.communities) == 1
    assert sorted(result.communities[0]) == sorted(node.node_id for node in duplicate.evidence_nodes)
