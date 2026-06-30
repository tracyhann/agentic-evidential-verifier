from agentic_ev.data import make_base_graphs
from agentic_ev.metrics import evaluate_graphs, summarize_metrics
from agentic_ev.stress import generate_stress_graphs


def _summary_rows():
    graphs = generate_stress_graphs(make_base_graphs(count=30, seed=51), seed=51)
    return summarize_metrics(evaluate_graphs(graphs))


def test_evaluation_acceptance_rows_check_thresholds_truthfully():
    from agentic_ev.evaluation import evaluation_acceptance_rows

    rows = evaluation_acceptance_rows(_summary_rows())
    by_check = {row["check"]: row for row in rows}

    assert by_check[
        "corrected_duplicate_inflation_slope_80pct_lower_than_naive"
    ]["passed"] is True
    assert by_check["corrected_copy_invariance_error_small"]["passed"] is True
    assert by_check[
        "independent_evidence_slope_positive_above_duplicate_slope"
    ]["passed"] is True
    assert by_check["rare_refute_retention_not_collapsed"]["passed"] is True
    assert by_check["calibration_delta_ece_or_brier_improves"]["passed"] is True
    assert by_check["calibration_ece_improves"]["passed"] is False
    assert by_check["calibration_brier_improves"]["passed"] is True


def test_evaluation_report_contains_statistical_scope_and_calibration_caveat():
    from agentic_ev.evaluation import evaluation_acceptance_rows, evaluation_report

    rows = evaluation_acceptance_rows(_summary_rows())
    report = evaluation_report(rows, base_target_count=30)

    assert "Primary unit: base target" in report
    assert "Oracle-only run: deterministic synthetic generation" in report
    assert "Corrected duplicate inflation slope at least 80 percent lower than naive: yes" in report
    assert "Calibration ECE improved vs naive: no" in report
    assert "Calibration Brier improved vs naive: yes" in report
    assert "Calibration delta passes via ECE or Brier: yes" in report
