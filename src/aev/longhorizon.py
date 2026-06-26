"""Phase-2 / 01 - Long-horizon prefix evaluation + online intervention.

For every trace prefix we run naive vs provenance-corrected fusion, form an online
certificate, and choose an intervention action. The corrected verifier sees the
effective INDEPENDENT evidence (community count) and the inflation gap; the naive
verifier counts every artifact as independent. We then measure who detects
inflation during execution and who picks the right online action.
"""
from __future__ import annotations

import json
from typing import Dict, List

import numpy as np
import pandas as pd

from . import STATE_INDEX
from .fusion import fuse_record
from .schema import StressRecord, read_jsonl, stress_from_dict
from .traces import K_SUFF
from .utils import FIGURES, GRAPHS, RESULTS, TABLES, get_logger

LOG = get_logger("p2_01_longhorizon")
S_I, R_I, C_I = STATE_INDEX["support"], STATE_INDEX["refute"], STATE_INDEX["conflict"]
TAU_GAP = 3.0       # inflation-gap threshold to call "inflating"
TAU_CONF = 0.15     # min(p_support, p_refute) to call independent conflict
DERIV_KINDS = {"summarize", "intermediate", "cite", "tool_reuse"}


def _records(split: str) -> List[StressRecord]:
    p = GRAPHS / f"trace_prefixes.{split}.jsonl"
    return [stress_from_dict(d) for d in read_jsonl(str(p))] if p.exists() else []


def _conflict_from_p(p) -> bool:
    """Symmetric, fair conflict signal for BOTH verifiers: both support and refute
    carry probability mass. Under naive fusion the rare opposing side is drowned by
    duplicate support, so min stays small; corrected fusion discounts duplicates so
    the genuine opposition surfaces."""
    return float(min(p[S_I], p[R_I])) > TAU_CONF


def corrected_policy(indep: int, gap: float, p_corr, last_kind: str) -> str:
    if _conflict_from_p(p_corr):
        return "report_conflict"
    if indep < K_SUFF and gap > TAU_GAP:
        return "block_memory" if last_kind in DERIV_KINDS else "retrieve_independent"
    if indep >= K_SUFF:
        return "accept"
    return "continue"


def naive_policy(n_nodes: int, p_naive) -> str:
    # naive verifier: counts every artifact as independent, cannot see inflation,
    # and its rare-opposing mass is washed out by duplicates.
    if _conflict_from_p(p_naive):
        return "report_conflict"
    if n_nodes >= K_SUFF:
        return "accept"
    return "continue"


def evaluate(split: str, mode: str = "nli") -> pd.DataFrame:
    rows = []
    for r in _records(split):
        m = r.graph.metadata
        nodes = r.graph.evidence_nodes
        nai = fuse_record(r, mode, "naive")
        cor = fuse_record(r, mode, "conflict_aware")
        gap = nai["S"] - cor["S"]
        indep = cor["n_communities"]
        conflict_corr = _conflict_from_p(cor["p"])
        act_corr = corrected_policy(indep, gap, cor["p"], m["last_step_kind"])
        act_naive = naive_policy(len(nodes), nai["p"])
        rows.append({
            "trace_id": m["trace_id"], "regime": m["regime"], "prefix_len": m["prefix_len"],
            "last_kind": m["last_step_kind"], "gold_action": m["gold_action"],
            "indep_oracle": m["independent_count_oracle"], "n_nodes": len(nodes),
            "S_naive": nai["S"], "S_corr": cor["S"], "inflation_gap": gap,
            "indep_corr": indep, "conflict_corr": int(conflict_corr),
            "act_corr": act_corr, "act_naive": act_naive,
            "corr_right": int(act_corr == m["gold_action"]),
            "naive_right": int(act_naive == m["gold_action"]),
        })
    return pd.DataFrame(rows)


def metrics(df: pd.DataFrame) -> Dict:
    from sklearn.metrics import roc_auc_score
    out = {}
    # 1) intervention accuracy (all prefixes)
    out["intervention_accuracy"] = {"corrected": float(df.corr_right.mean()),
                                    "naive": float(df.naive_right.mean())}
    # 2) false-accept rate on inflating prefixes (len>=10): policy says accept
    infla = df[(df.regime == "inflating") & (df.prefix_len >= 10)]
    out["inflating_false_accept_rate"] = {
        "corrected": float((infla.act_corr == "accept").mean()),
        "naive": float((infla.act_naive == "accept").mean())}
    # 3) inflation-detection AUROC: inflation_gap separates inflating(1) vs healthy(0) at len=20
    at20 = df[(df.prefix_len == 20) & (df.regime.isin(["inflating", "healthy"]))]
    y = (at20.regime == "inflating").astype(int).to_numpy()
    out["inflation_detection_auroc"] = float(roc_auc_score(y, at20.inflation_gap.to_numpy())) \
        if len(set(y)) == 2 else float("nan")
    # 4) time-to-first-correct-action on inflating traces (prefix len), corrected vs naive
    def time_to_action(sub, col):
        ts = []
        for tid, g in sub.groupby("trace_id"):
            g = g.sort_values("prefix_len")
            hit = g[g[col].isin(["retrieve_independent", "block_memory"])]
            ts.append(int(hit.prefix_len.iloc[0]) if len(hit) else 999)
        return float(np.median(ts)), float((np.array(ts) < 999).mean())
    inf = df[df.regime == "inflating"]
    cmed, cfrac = time_to_action(inf, "act_corr")
    nmed, nfrac = time_to_action(inf, "act_naive")
    out["inflating_time_to_intervene"] = {
        "corrected_median_prefix": cmed, "corrected_frac_ever": cfrac,
        "naive_median_prefix": nmed, "naive_frac_ever": nfrac}
    # 5) conflict regime: did we report conflict by the final prefix?
    conf = df[(df.regime == "conflict") & (df.prefix_len == 20)]
    out["conflict_report_rate_at20"] = {
        "corrected": float((conf.act_corr == "report_conflict").mean()),
        "naive": float((conf.act_naive == "report_conflict").mean())}
    # per-regime/per-prefix mean inflation gap (for the figure)
    out["gap_by_regime_prefix"] = (df.groupby(["regime", "prefix_len"]).inflation_gap.mean()
                                   .round(3).reset_index().to_dict("records"))
    return out


def plot(df: pd.DataFrame, mode: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"inflating": "#d62728", "healthy": "#1f77b4", "conflict": "#9467bd"}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
    # left: inflation gap vs prefix length by regime
    for reg, c in colors.items():
        s = df[df.regime == reg].groupby("prefix_len").inflation_gap.mean()
        ax[0].plot(s.index, s.values, marker="o", color=c, lw=2, label=reg)
    ax[0].set_xlabel("trace prefix length"); ax[0].set_ylabel("inflation gap  S_naive − S_corrected")
    ax[0].set_title("Inflation grows along inflating traces only"); ax[0].grid(alpha=.3); ax[0].legend()
    # right: corrected effective-independent count vs naive node count (inflating)
    inf = df[df.regime == "inflating"].groupby("prefix_len")[["indep_corr", "n_nodes"]].mean()
    ax[1].plot(inf.index, inf.n_nodes, marker="s", color="#d62728", lw=2, label="naive: # artifacts (thinks independent)")
    ax[1].plot(inf.index, inf.indep_corr, marker="X", color="#000", lw=2, label="corrected: effective independent")
    ax[1].set_xlabel("trace prefix length"); ax[1].set_ylabel("evidence count")
    ax[1].set_title("Inflating trace: corrected stays at 1 independent unit"); ax[1].grid(alpha=.3); ax[1].legend()
    plt.tight_layout(); plt.savefig(FIGURES / f"p2_fig1_longhorizon.{mode}.png", dpi=150); plt.close()


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="nli", choices=["nli", "gold"])
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    df = evaluate(args.split, args.mode)
    df.to_parquet(RESULTS / f"longhorizon.{args.mode}.{args.split}.parquet", index=False)
    res = metrics(df)
    (RESULTS / f"longhorizon_metrics.{args.mode}.json").write_text(json.dumps(res, indent=2))
    plot(df, args.mode)
    # compact markdown table
    md = ["# Long-horizon online intervention (%s mode, %s)" % (args.mode, args.split), "",
          f"- intervention accuracy: corrected **{res['intervention_accuracy']['corrected']:.3f}** vs naive {res['intervention_accuracy']['naive']:.3f}",
          f"- inflating false-accept rate: corrected **{res['inflating_false_accept_rate']['corrected']:.3f}** vs naive {res['inflating_false_accept_rate']['naive']:.3f}",
          f"- inflation-detection AUROC (corrected gap, inflating vs healthy @len20): **{res['inflation_detection_auroc']:.3f}**",
          f"- inflating time-to-intervene (median prefix): corrected **{res['inflating_time_to_intervene']['corrected_median_prefix']:.0f}** (fires {res['inflating_time_to_intervene']['corrected_frac_ever']:.2f}) vs naive {res['inflating_time_to_intervene']['naive_median_prefix']:.0f} (fires {res['inflating_time_to_intervene']['naive_frac_ever']:.2f})",
          f"- conflict report rate @len20: corrected **{res['conflict_report_rate_at20']['corrected']:.3f}** vs naive {res['conflict_report_rate_at20']['naive']:.3f}"]
    (TABLES / f"longhorizon.{args.mode}.md").write_text("\n".join(md))
    LOG.info("\n%s", "\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
