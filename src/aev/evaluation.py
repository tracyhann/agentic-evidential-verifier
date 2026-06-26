"""Component 08 - evaluation driver.

Reads the predictions table and produces the main metric tables (with bootstrap
CIs), the per-family calibration table, and the headline paired-bootstrap
significance test (naive vs corrected).
"""
from __future__ import annotations

import json
from typing import Dict, List

import numpy as np
import pandas as pd

from . import metrics as M
from .utils import RESULTS, TABLES, get_logger

LOG = get_logger("08_eval")

DEP_STRESS = ["duplicate_x2", "duplicate_x5", "duplicate_x10", "paraphrase_duplicate",
              "memory_summary", "intermediate_claim_reuse", "untagged_paraphrase",
              "same_source_chunks"]
SYSTEM_ORDER = ["naive_edl", "softmax", "source_dedup", "semantic_dedup",
                "provenance_only", "semantic_only_dep", "learned_corrected", "oracle_corrected"]

FEATURE_ACCESS = {  # for the honest baseline-access table
    "system": ["naive_edl", "softmax", "source_dedup", "semantic_dedup",
               "provenance_only", "semantic_only_dep", "learned_corrected", "oracle_corrected"],
    "text": ["yes"] * 8,
    "source/doc ids": ["no", "no", "yes", "no", "yes", "no", "yes", "yes"],
    "semantic emb": ["no", "no", "no", "yes", "no", "yes", "yes", "no"],
    "explicit provenance": ["no", "no", "no", "no", "yes", "no", "yes", "yes"],
    "oracle dependency": ["no"] * 7 + ["yes"],
}


def evaluate_mode(mode: str, split: str = "test") -> Dict:
    path = RESULTS / f"predictions.{mode}.{split}.parquet"
    df = pd.read_parquet(path)
    systems = [s for s in SYSTEM_ORDER if s in df.system.unique()]
    out = {"mode": mode, "split": split, "systems": {}}

    for s in systems:
        sub = df[df.system == s]
        ci_copy = M.bootstrap_ci(M.copy_invariance(sub, "S"))
        ci_deriv = M.bootstrap_ci(M.derivative_inflation(sub))
        ci_infl = M.bootstrap_ci(M.inflation_slope(sub))
        ci_ind = M.bootstrap_ci(M.independent_slope(sub))
        clean = M.calib_block(sub[sub.family == "clean_single"])
        stress = M.calib_block(sub[sub.family.isin(DEP_STRESS)])
        rec = {
            "copy_invariance_S": {"mean": ci_copy[0], "lo": ci_copy[1], "hi": ci_copy[2]},
            "derivative_inflation_S": {"mean": ci_deriv[0], "lo": ci_deriv[1], "hi": ci_deriv[2]},
            "inflation_slope_S": {"mean": ci_infl[0], "lo": ci_infl[1], "hi": ci_infl[2]},
            "independent_slope_S": {"mean": ci_ind[0], "lo": ci_ind[1], "hi": ci_ind[2]},
            "conflict_preservation_rate": M.conflict_preservation_rate(sub),
            "overconfident_support_rate": M.overconfident_support_rate(sub),
            "rare_refute_curve": M.rare_refute_curve(sub),
            "clean": clean, "stressed": stress,
            "ece_delta_clean_minus_stress": clean["ece"] - stress["ece"],
        }
        out["systems"][s] = rec

    # headline: paired bootstrap naive vs oracle inflation slope (per base)
    naive = df[df.system == "naive_edl"]
    oracle = df[df.system == "oracle_corrected"]
    a = M.per_base_metric(naive, lambda g: M.inflation_slope(g))
    b = M.per_base_metric(oracle, lambda g: M.inflation_slope(g))
    diff, lo, hi, pval = M.paired_bootstrap_diff(a, b)
    out["headline_inflation_slope_naive_minus_oracle"] = {
        "diff": diff, "lo": lo, "hi": hi, "pval": pval,
        "naive_mean": float(np.nanmean(list(a.values()))),
        "oracle_mean": float(np.nanmean(list(b.values()))),
        "reduction_pct": float(100 * (1 - np.nanmean(list(b.values())) / max(1e-9, np.nanmean(list(a.values()))))),
    }
    return out


def _fmt_ci(d):
    return f"{d['mean']:.2f} [{d['lo']:.2f},{d['hi']:.2f}]"


def write_tables(res: Dict, mode: str) -> None:
    sysrec = res["systems"]
    # main metrics table
    rows = []
    for s, r in sysrec.items():
        rows.append({
            "system": s,
            "copy_inv_S(↓)": _fmt_ci(r["copy_invariance_S"]),
            "deriv_inflation(↓)": _fmt_ci(r["derivative_inflation_S"]),
            "inflation_slope(↓)": _fmt_ci(r["inflation_slope_S"]),
            "independent_slope(↑)": _fmt_ci(r["independent_slope_S"]),
            "conflict_preserve(↑)": f"{r['conflict_preservation_rate']:.3f}",
            "overconf_support(↓)": f"{r['overconfident_support_rate']:.3f}",
            "ECE_clean(↓)": f"{r['clean']['ece']:.3f}",
            "ECE_stress(↓)": f"{r['stressed']['ece']:.3f}",
            "Brier_stress(↓)": f"{r['stressed']['brier']:.3f}",
            "NLL_stress(↓)": f"{r['stressed']['nll']:.3f}",
            "acc_stress": f"{r['stressed']['acc']:.3f}",
        })
    main = pd.DataFrame(rows)
    main.to_csv(TABLES / f"main_metrics.{mode}.csv", index=False)
    (TABLES / f"main_metrics.{mode}.md").write_text(main.to_markdown(index=False))

    # rare-refute curve table
    rr = pd.DataFrame({s: r["rare_refute_curve"] for s, r in sysrec.items()}).T
    rr.index.name = "system"
    rr.columns = [f"k={c}" for c in rr.columns]
    rr.to_csv(TABLES / f"rare_refute_curve.{mode}.csv")
    (TABLES / f"rare_refute_curve.{mode}.md").write_text(rr.round(3).to_markdown())

    # feature access table (static)
    fa = pd.DataFrame(FEATURE_ACCESS)
    fa = fa[fa.system.isin(sysrec.keys())]
    (TABLES / "feature_access.md").write_text(fa.to_markdown(index=False))
    fa.to_csv(TABLES / "feature_access.csv", index=False)


def per_family_calibration(mode: str, split: str = "test") -> pd.DataFrame:
    df = pd.read_parquet(RESULTS / f"predictions.{mode}.{split}.parquet")
    fams = ["clean_single"] + DEP_STRESS
    rows = []
    for fam in fams:
        for s in ["naive_edl", "oracle_corrected"]:
            blk = M.calib_block(df[(df.system == s) & (df.family == fam)])
            rows.append({"family": fam, "system": s, "ECE": round(blk["ece"], 4),
                         "Brier": round(blk["brier"], 4), "NLL": round(blk["nll"], 4)})
    pf = pd.DataFrame(rows)
    pf.to_csv(TABLES / f"per_family_calibration.{mode}.csv", index=False)
    (TABLES / f"per_family_calibration.{mode}.md").write_text(pf.to_markdown(index=False))
    return pf


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["gold", "nli"])
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    allres = {}
    for mode in args.modes:
        res = evaluate_mode(mode, args.split)
        write_tables(res, mode)
        per_family_calibration(mode, args.split)
        (RESULTS / f"metrics.{mode}.json").write_text(json.dumps(res, indent=2))
        allres[mode] = res
        h = res["headline_inflation_slope_naive_minus_oracle"]
        LOG.info("[%s] inflation slope: naive=%.2f oracle=%.2f reduction=%.1f%% (p=%.3f)",
                 mode, h["naive_mean"], h["oracle_mean"], h["reduction_pct"], h["pval"])
    (RESULTS / "metrics.all.json").write_text(json.dumps(allres, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
