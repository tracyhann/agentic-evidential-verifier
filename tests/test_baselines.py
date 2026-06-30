from agentic_ev.data import make_base_graphs
from agentic_ev.stress import generate_stress_graphs


def test_baseline_access_table_marks_feature_policy_truthfully():
    from agentic_ev.baselines import baseline_access_table

    rows = baseline_access_table()
    by_method = {row["method"]: row for row in rows}

    assert "naive_edl_sum" in by_method
    assert "softmax_mean" in by_method
    assert "softmax_source_vote" in by_method
    assert "semantic_dedup" in by_method
    assert "oracle_provenance_corrected_edl" in by_method
    assert by_method["softmax_mean"]["is_edl"] is False
    assert by_method["softmax_source_vote"]["is_edl"] is False
    assert by_method["softmax_mean"]["uses_gold_labels"] is False
    assert by_method["source_dedup"]["uses_source_document_ids"] is True
    assert by_method["source_dedup"]["uses_parent_derivation_links"] is False
    assert by_method["semantic_dedup"]["uses_text_content"] is True
    assert by_method["semantic_dedup"]["uses_source_document_ids"] is False
    assert by_method["oracle_provenance_corrected_edl"]["uses_oracle_dependency_labels"] is True
    assert sum(1 for row in rows if row["is_implemented"] and not row["is_edl"]) >= 2


def test_probability_only_baselines_emit_probabilities_without_edl_mass_claim():
    from agentic_ev.baselines import baseline_records

    graph = next(
        graph
        for graph in generate_stress_graphs(make_base_graphs(count=1, seed=41), seed=41)
        if graph.perturbation_family == "duplicate_x10"
    )

    records = baseline_records([graph], methods=("softmax_mean", "softmax_source_vote"))

    assert {record["method"] for record in records} == {
        "softmax_mean",
        "softmax_source_vote",
    }
    for record in records:
        assert record["edl_mass_exposed"] is False
        assert record["concentration"] is None
        assert set(record["probabilities"]) == {
            "support",
            "refute",
            "insufficient",
            "conflict",
        }
        assert abs(sum(record["probabilities"].values()) - 1.0) < 1e-9


def test_baseline_records_can_reuse_precomputed_fusion_records():
    from agentic_ev.baselines import baseline_records

    graph = generate_stress_graphs(make_base_graphs(count=1, seed=43), seed=43)[0]
    precomputed = [
        {
            "base_example_id": graph.base_example_id,
            "perturbation_id": graph.perturbation_id,
            "perturbation_family": graph.perturbation_family,
            "method": "naive_edl_sum",
            "concentration": 14.0,
            "probabilities": {
                "support": 0.7,
                "refute": 0.1,
                "insufficient": 0.1,
                "conflict": 0.1,
            },
            "support_probability": 0.7,
            "refute_probability": 0.1,
            "conflict_probability": 0.1,
        }
    ]

    records = baseline_records(
        [graph],
        methods=("naive_edl_sum",),
        precomputed_fusion_records=precomputed,
    )

    assert len(records) == 1
    assert records[0]["method"] == "naive_edl_sum"
    assert records[0]["edl_mass_exposed"] is True
    assert records[0]["concentration"] == 14.0


def test_baseline_report_includes_access_and_limitations():
    from agentic_ev.baselines import baseline_records, baseline_report

    graphs = generate_stress_graphs(make_base_graphs(count=12, seed=41), seed=41)
    records = baseline_records(graphs)

    report = baseline_report(records)

    assert "At least two non-EDL baselines implemented: yes" in report
    assert "Semantic-only baseline included: yes" in report
    assert "Oracle baseline clearly labeled: yes" in report
    assert "Feature Access Table" in report
    assert "softmax_mean" in report
    assert "oracle_provenance_corrected_edl" in report
