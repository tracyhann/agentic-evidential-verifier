"""Emit a submission-grade LaTeX main table from metrics.<mode>.json.

Keeps the 6 most decisive columns and bolds our two rows. Numbers are read from
the evaluation artifacts so the table never drifts from the results.
"""
from __future__ import annotations

import json

from .utils import RESULTS, TABLES, get_logger

LOG = get_logger("latex_table")

DISPLAY = {
    "naive_edl": "Naive EDL",
    "softmax": "Softmax",
    "source_dedup": "Source dedup",
    "semantic_dedup": "Semantic dedup",
    "provenance_only": "Provenance-only",
    "semantic_only_dep": "Semantic-only dep.",
    "learned_corrected": r"\textbf{Learned-corrected (ours)}",
    "oracle_corrected": r"\textbf{Oracle-corrected (ours)}",
}
OURS = {"learned_corrected", "oracle_corrected"}
ROW_ORDER = ["naive_edl", "softmax", "source_dedup", "semantic_dedup",
             "provenance_only", "semantic_only_dep", "learned_corrected", "oracle_corrected"]


def _num(x):
    if x is None or (isinstance(x, float) and (x != x)):
        return "--"
    if abs(x) < 5e-3:      # avoid "-0.00"
        x = 0.0
    return f"{x:.2f}"


def build(mode: str = "nli") -> str:
    res = json.loads((RESULTS / f"metrics.{mode}.json").read_text())["systems"]

    def cell(sys, getter, bold):
        v = getter(res[sys]) if sys in res else None
        s = _num(v)
        return r"\textbf{" + s + "}" if (bold and s != "--") else s

    cols = [
        ("Infl.\\,slope$\\downarrow$", lambda r: r["inflation_slope_S"]["mean"]),
        ("Deriv.\\,infl.$\\downarrow$", lambda r: r["derivative_inflation_S"]["mean"]),
        ("Indep.\\,slope$\\uparrow$", lambda r: r["independent_slope_S"]["mean"]),
        ("Confl.\\,pres.$\\uparrow$", lambda r: r["conflict_preservation_rate"]),
        ("Overconf.$\\downarrow$", lambda r: r["overconfident_support_rate"]),
        ("ECE$_{\\mathrm{stress}}\\downarrow$", lambda r: r["stressed"]["ece"]),
    ]
    lines = [
        r"\begin{table}[t]", r"\centering", r"\small",
        r"\caption{Provenance-corrected evidential fusion vs.\ baselines on the AVeriTeC "
        r"dependency-stress benchmark (realistic NLI local scorer, test split; bootstrap means). "
        r"$\downarrow$/$\uparrow$: lower/higher is better. \textbf{Bold}: ours. Softmax has no "
        r"Dirichlet mass (``--''). Every baseline collapses on at least one axis "
        r"(source dedup misses derivatives; semantic dedup destroys independent evidence; "
        r"provenance-only misses untagged paraphrase); only our methods pass all, and the "
        r"learned estimator matches the oracle.}",
        r"\label{tab:main}",
        r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule",
        "System & " + " & ".join(c[0] for c in cols) + r" \\", r"\midrule",
    ]
    for i, sys in enumerate(ROW_ORDER):
        if sys not in res:
            continue
        bold = sys in OURS
        row = DISPLAY[sys] + " & " + " & ".join(cell(sys, g, bold) for _, g in cols) + r" \\"
        lines.append(row)
        if sys == "semantic_only_dep":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="nli")
    args = ap.parse_args()
    tex = build(args.mode)
    out = TABLES / f"main_table.{args.mode}.tex"
    out.write_text(tex)
    LOG.info("wrote %s\n%s", out, tex)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
