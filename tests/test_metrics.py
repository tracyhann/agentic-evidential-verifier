from agentic_ev.metrics import (
    brier_score,
    copy_invariance_error,
    ece_score,
    evidence_inflation_slope,
    evaluate_graphs,
    independent_evidence_slope,
    rare_refute_retention,
    summarize_metrics_by_split,
)
from agentic_ev.data import make_base_graphs
from agentic_ev.fusion import fusion_records
from agentic_ev.stress import generate_stress_graphs


def test_metric_calculations_on_known_rows():
    rows = [
        {
            "base_example_id": "b0",
            "method": "naive_edl_sum",
            "perturbation_family": "clean_single",
            "duplicate_count": 1,
            "independent_evidence_count": 1,
            "concentration": 10.0,
            "refute_probability": 0.05,
            "conflict_probability": 0.05,
        },
        {
            "base_example_id": "b0",
            "method": "naive_edl_sum",
            "perturbation_family": "duplicate_x10",
            "duplicate_count": 10,
            "independent_evidence_count": 1,
            "concentration": 100.0,
            "refute_probability": 0.02,
            "conflict_probability": 0.03,
        },
        {
            "base_example_id": "b0",
            "method": "oracle_provenance_corrected_edl",
            "perturbation_family": "clean_single",
            "duplicate_count": 1,
            "independent_evidence_count": 1,
            "concentration": 10.0,
            "refute_probability": 0.05,
            "conflict_probability": 0.05,
        },
        {
            "base_example_id": "b0",
            "method": "oracle_provenance_corrected_edl",
            "perturbation_family": "duplicate_x10",
            "duplicate_count": 10,
            "independent_evidence_count": 1,
            "concentration": 10.0,
            "refute_probability": 0.05,
            "conflict_probability": 0.05,
        },
        {
            "base_example_id": "b0",
            "method": "oracle_provenance_corrected_edl",
            "perturbation_family": "independent_support",
            "duplicate_count": 1,
            "independent_evidence_count": 3,
            "concentration": 28.0,
            "refute_probability": 0.05,
            "conflict_probability": 0.05,
        },
        {
            "base_example_id": "b0",
            "method": "oracle_provenance_corrected_edl",
            "perturbation_family": "duplicate_support_plus_rare_refute",
            "duplicate_count": 10,
            "independent_evidence_count": 2,
            "concentration": 26.0,
            "refute_probability": 0.28,
            "conflict_probability": 0.24,
        },
    ]

    assert copy_invariance_error(rows, "oracle_provenance_corrected_edl") == 0.0
    assert evidence_inflation_slope(rows, "naive_edl_sum") == 10.0
    assert evidence_inflation_slope(rows, "oracle_provenance_corrected_edl") == 0.0
    assert independent_evidence_slope(rows, "oracle_provenance_corrected_edl") == 9.0
    assert rare_refute_retention(rows, "oracle_provenance_corrected_edl") == 0.52


def test_calibration_metrics_on_known_probabilities():
    probability_rows = [
        {"probabilities": {"support": 0.8, "refute": 0.1, "insufficient": 0.1, "conflict": 0.0}, "gold_label": "support"},
        {"probabilities": {"support": 0.2, "refute": 0.7, "insufficient": 0.1, "conflict": 0.0}, "gold_label": "refute"},
    ]

    assert round(brier_score(probability_rows), 6) == 0.1
    assert round(ece_score(probability_rows, bins=2), 6) == 0.25


def test_evaluation_rows_and_summaries_are_split_aware_by_base_target():
    base_graphs = make_base_graphs(count=9, seed=7)
    stressed_graphs = generate_stress_graphs(base_graphs, seed=7)

    rows = evaluate_graphs(stressed_graphs)
    assert {row["split"] for row in rows} == {"train", "dev", "test"}
    for row in rows:
        base = next(
            graph
            for graph in base_graphs
            if graph.example_id == row["base_example_id"]
        )
        assert row["split"] == base.labels["split"]

    split_rows = summarize_metrics_by_split(rows)
    assert {row["split"] for row in split_rows} == {"train", "dev", "test"}
    assert {
        (row["split"], row["method"])
        for row in split_rows
        if row["method"] == "oracle_provenance_corrected_edl"
    } == {
        ("train", "oracle_provenance_corrected_edl"),
        ("dev", "oracle_provenance_corrected_edl"),
        ("test", "oracle_provenance_corrected_edl"),
    }


def test_evaluation_can_use_precomputed_fusion_records():
    graph = generate_stress_graphs(make_base_graphs(count=1, seed=11), seed=11)[0]
    precomputed = fusion_records([graph], methods=("naive_edl_sum",))

    rows = evaluate_graphs(
        [graph],
        methods=("naive_edl_sum",),
        precomputed_fusion_records=precomputed,
    )

    assert len(rows) == 1
    assert rows[0]["method"] == "naive_edl_sum"
    assert rows[0]["concentration"] == precomputed[0]["concentration"]
    assert rows[0]["probabilities"] == precomputed[0]["probabilities"]
