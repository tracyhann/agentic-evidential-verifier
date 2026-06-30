from agentic_ev.data import make_base_graphs
from agentic_ev.edl import synthetic_evidence_vectors
from agentic_ev.fusion import FUSION_METHODS, fuse_graph
from agentic_ev.stress import generate_stress_graphs


def _graphs():
    base_graph = make_base_graphs(count=1, seed=17)[0]
    return {
        graph.perturbation_family: graph
        for graph in generate_stress_graphs([base_graph], seed=17)
    }


def test_naive_concentration_rises_under_duplicates_but_oracle_stays_flat():
    graphs = _graphs()
    clean = graphs["clean_single"]
    duplicate = graphs["duplicate_x10"]

    clean_vectors = synthetic_evidence_vectors(clean)
    duplicate_vectors = synthetic_evidence_vectors(duplicate)
    naive_clean = fuse_graph(clean, clean_vectors, method="naive_edl_sum")
    naive_duplicate = fuse_graph(duplicate, duplicate_vectors, method="naive_edl_sum")
    oracle_clean = fuse_graph(
        clean, clean_vectors, method="oracle_provenance_corrected_edl"
    )
    oracle_duplicate = fuse_graph(
        duplicate, duplicate_vectors, method="oracle_provenance_corrected_edl"
    )

    assert naive_duplicate.concentration > naive_clean.concentration * 4
    assert abs(oracle_duplicate.concentration - oracle_clean.concentration) < 1e-9


def test_oracle_concentration_increases_for_independent_support():
    graphs = _graphs()
    clean = graphs["clean_single"]
    independent = graphs["independent_support"]

    clean_result = fuse_graph(
        clean,
        synthetic_evidence_vectors(clean),
        method="oracle_provenance_corrected_edl",
    )
    independent_result = fuse_graph(
        independent,
        synthetic_evidence_vectors(independent),
        method="oracle_provenance_corrected_edl",
    )

    assert independent_result.effective_independent_count > clean_result.effective_independent_count
    assert independent_result.concentration > clean_result.concentration


def test_oracle_retains_rare_independent_refute_against_duplicate_support():
    graph = _graphs()["duplicate_support_plus_rare_refute"]

    naive = fuse_graph(graph, synthetic_evidence_vectors(graph), method="naive_edl_sum")
    oracle = fuse_graph(
        graph,
        synthetic_evidence_vectors(graph),
        method="oracle_provenance_corrected_edl",
    )

    naive_refute_or_conflict = naive.probabilities["refute"] + naive.probabilities["conflict"]
    oracle_refute_or_conflict = (
        oracle.probabilities["refute"] + oracle.probabilities["conflict"]
    )

    assert oracle_refute_or_conflict > naive_refute_or_conflict
    assert oracle.probabilities["support"] < 0.55


def test_fusion_records_include_raw_corrected_gap_and_dirichlet_outputs():
    from agentic_ev.fusion import fusion_records

    graph = _graphs()["duplicate_x10"]

    records = fusion_records([graph], methods=FUSION_METHODS)

    assert len(records) == len(FUSION_METHODS)
    naive = next(record for record in records if record["method"] == "naive_edl_sum")
    oracle = next(
        record
        for record in records
        if record["method"] == "oracle_provenance_corrected_edl"
    )
    assert set(oracle["alpha"]) == {"support", "refute", "insufficient", "conflict"}
    assert set(oracle["probabilities"]) == {"support", "refute", "insufficient", "conflict"}
    assert oracle["concentration"] == sum(oracle["alpha"].values())
    assert oracle["vacuity"] == 4 / oracle["concentration"]
    assert naive["inflation_gap_vs_naive"] == 0.0
    assert oracle["inflation_gap_vs_naive"] > 0.0
    assert oracle["effective_independent_count"] == 1


def test_fusion_report_checks_acceptance_behaviors():
    from agentic_ev.fusion import fusion_records, fusion_report

    base_graphs = make_base_graphs(count=12, seed=17)
    records = fusion_records(generate_stress_graphs(base_graphs, seed=17))

    report = fusion_report(records)

    assert "Duplicate x10 corrected concentration flat: yes" in report
    assert "Naive duplicate concentration rises: yes" in report
    assert "Independent support increases corrected concentration: yes" in report
    assert "Independent refute/conflict retained: yes" in report
    assert "Rare refute retained against duplicate support: yes" in report
