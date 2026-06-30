from __future__ import annotations

import csv
from pathlib import Path
from typing import List


def evaluation_acceptance_rows(summary_rows: List[dict]) -> List[dict]:
    by_method = {str(row["method"]): row for row in summary_rows}
    naive = by_method["naive_edl_sum"]
    corrected = by_method["oracle_provenance_corrected_edl"]

    naive_slope = float(naive["evidence_inflation_slope"])
    corrected_slope = float(corrected["evidence_inflation_slope"])
    slope_reduction = (
        (naive_slope - corrected_slope) / naive_slope if naive_slope > 0 else 0.0
    )
    ece_delta = float(naive["ece"]) - float(corrected["ece"])
    brier_delta = float(naive["brier_score"]) - float(corrected["brier_score"])
    rows = [
        {
            "check": "corrected_duplicate_inflation_slope_80pct_lower_than_naive",
            "value": slope_reduction,
            "threshold": 0.8,
            "passed": slope_reduction >= 0.8,
            "detail": "Corrected duplicate inflation slope should be at least 80 percent lower than naive.",
        },
        {
            "check": "corrected_copy_invariance_error_small",
            "value": float(corrected["copy_invariance_error"]),
            "threshold": 1e-6,
            "passed": float(corrected["copy_invariance_error"]) <= 1e-6,
            "detail": "Corrected duplicate copy-invariance error should be near zero.",
        },
        {
            "check": "independent_evidence_slope_positive_above_duplicate_slope",
            "value": float(corrected["independent_evidence_slope"]),
            "threshold": max(0.0, corrected_slope),
            "passed": float(corrected["independent_evidence_slope"])
            > max(0.0, corrected_slope),
            "detail": "Corrected fusion should still reward independent evidence.",
        },
        {
            "check": "rare_refute_retention_not_collapsed",
            "value": float(corrected["rare_refute_retention"])
            - float(naive["rare_refute_retention"]),
            "threshold": 0.0,
            "passed": float(corrected["rare_refute_retention"])
            > float(naive["rare_refute_retention"]),
            "detail": "Corrected refute/conflict signal should exceed naive under duplicate support plus rare refute.",
        },
        {
            "check": "calibration_ece_improves",
            "value": ece_delta,
            "threshold": 0.0,
            "passed": ece_delta > 0.0,
            "detail": "Positive value means naive ECE minus corrected ECE is positive.",
        },
        {
            "check": "calibration_brier_improves",
            "value": brier_delta,
            "threshold": 0.0,
            "passed": brier_delta > 0.0,
            "detail": "Positive value means naive Brier minus corrected Brier is positive.",
        },
        {
            "check": "calibration_delta_ece_or_brier_improves",
            "value": max(ece_delta, brier_delta),
            "threshold": 0.0,
            "passed": ece_delta > 0.0 or brier_delta > 0.0,
            "detail": "Initial threshold accepts ECE or Brier improvement under dependency shift.",
        },
    ]
    return rows


def evaluation_report(acceptance_rows: List[dict], *, base_target_count: int) -> str:
    by_check = {str(row["check"]): row for row in acceptance_rows}
    lines = [
        "# Evaluation Report",
        "",
        f"Base targets: {base_target_count}",
        "Primary unit: base target",
        "Oracle-only run: deterministic synthetic generation",
        "Confidence intervals: emitted in required plot companion CSV files",
        "",
        "## Acceptance Thresholds",
        "",
        "- Corrected duplicate inflation slope at least 80 percent lower than naive: "
        + _yes_no(
            by_check[
                "corrected_duplicate_inflation_slope_80pct_lower_than_naive"
            ]["passed"]
        ),
        "- Corrected copy-invariance error small: "
        + _yes_no(by_check["corrected_copy_invariance_error_small"]["passed"]),
        "- Independent evidence slope positive and above duplicate slope: "
        + _yes_no(
            by_check[
                "independent_evidence_slope_positive_above_duplicate_slope"
            ]["passed"]
        ),
        "- Rare refute retained against duplicate support: "
        + _yes_no(by_check["rare_refute_retention_not_collapsed"]["passed"]),
        "- Calibration ECE improved vs naive: "
        + _yes_no(by_check["calibration_ece_improves"]["passed"]),
        "- Calibration Brier improved vs naive: "
        + _yes_no(by_check["calibration_brier_improves"]["passed"]),
        "- Calibration delta passes via ECE or Brier: "
        + _yes_no(by_check["calibration_delta_ece_or_brier_improves"]["passed"]),
        "",
        "## Notes",
        "",
        "ECE and Brier are reported separately because calibration can move differently by metric.",
        "This evaluation is synthetic/oracle and should not be described as real long-horizon trace validation.",
        "",
    ]
    return "\n".join(lines)


def write_evaluation_acceptance_csv(path: str | Path, rows: List[dict]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["check", "value", "threshold", "passed", "detail"]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _yes_no(value: object) -> str:
    return "yes" if bool(value) else "no"
