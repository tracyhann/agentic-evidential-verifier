"""Component 09 - figures.

Five required figures (per the evaluation/reporting designs):
  1. duplicate count vs concentration S       (naive inflates, corrected flat)
  2. duplicate count vs p_support              (corrected stable)
  3. independent-evidence count vs concentration (corrected rises, semantic-dedup flat)
  4. duplicate-support count vs (p_refute+p_conflict)  (rare-refute retention)
  5. calibration by perturbation family        (ECE: naive vs corrected)
plus a method schematic.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .metrics import DSR_POINTS, DUP_POINTS, IND_POINTS  # noqa: E402
from .utils import FIGURES, RESULTS, get_logger  # noqa: E402

LOG = get_logger("09_plots")

PALETTE = {
    "naive_edl": ("#d62728", "o", "naive EDL"),
    "softmax": ("#9467bd", "v", "softmax"),
    "source_dedup": ("#8c564b", "s", "source dedup"),
    "semantic_dedup": ("#ff7f0e", "D", "semantic dedup"),
    "provenance_only": ("#2ca02c", "^", "provenance-only"),
    "semantic_only_dep": ("#bcbd22", "P", "semantic-only dep"),
    "learned_corrected": ("#1f77b4", "*", "learned-corrected (ours)"),
    "oracle_corrected": ("#000000", "X", "oracle-corrected (ours)"),
}


def _curve(df, points, ycol):
    """mean ycol per family mapped to integer x, per system."""
    inv = {k: v for k, v in points.items()}
    sub = df[df.family.isin(inv)].copy()
    sub["x"] = sub.family.map(inv)
    return sub.groupby(["system", "x"])[ycol].mean().reset_index()


def fig_line(df, points, ycol, ylabel, title, fname, systems, logy=False):
    plt.figure(figsize=(6.2, 4.4))
    g = _curve(df, points, ycol)
    for s in systems:
        c = g[g.system == s]
        if c.empty:
            continue
        col, mk, lab = PALETTE[s]
        plt.plot(c.x, c[ycol], marker=mk, color=col, label=lab, lw=2, ms=8)
    plt.xlabel("count")
    plt.ylabel(ylabel)
    plt.title(title)
    if logy:
        plt.yscale("log")
    plt.grid(alpha=0.3)
    plt.legend(fontsize=8, framealpha=0.9)
    plt.tight_layout()
    plt.savefig(FIGURES / fname, dpi=150)
    plt.close()


def fig_calibration(df, fname):
    fams = ["clean_single", "duplicate_x2", "duplicate_x5", "duplicate_x10",
            "paraphrase_duplicate", "memory_summary", "untagged_paraphrase", "same_source_chunks"]
    from . import metrics as M
    rows = {}
    for s in ["naive_edl", "oracle_corrected"]:
        rows[s] = [M.calib_block(df[(df.system == s) & (df.family == f)])["ece"] for f in fams]
    x = np.arange(len(fams))
    plt.figure(figsize=(8.2, 4.4))
    plt.bar(x - 0.2, rows["naive_edl"], 0.4, label="naive EDL", color="#d62728")
    plt.bar(x + 0.2, rows["oracle_corrected"], 0.4, label="oracle-corrected (ours)", color="#000000")
    plt.xticks(x, [f.replace("_", "\n") for f in fams], fontsize=8)
    plt.ylabel("ECE (↓)")
    plt.title("Calibration under dependency stress (NLI local scorer)")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES / fname, dpi=150)
    plt.close()


def fig_method_diagram(fname):
    fig, ax = plt.subplots(figsize=(9, 2.6))
    ax.axis("off")
    boxes = [
        (0.02, "Agent trace\n→ target-centered\nevidence graph", "#eef"),
        (0.22, "Local EDL\nscorer\n(per-node e_i)", "#efe"),
        (0.42, "Dependency\n(oracle / learned)\nD_ij, communities", "#ffe"),
        (0.62, "Provenance-corrected\n+ conflict-aware\nfusion", "#fee"),
        (0.82, "Certificate:\nraw vs corrected\nmass, conflict, action", "#eef"),
    ]
    for x, txt, col in boxes:
        ax.add_patch(plt.Rectangle((x, 0.25), 0.16, 0.5, fc=col, ec="black"))
        ax.text(x + 0.08, 0.5, txt, ha="center", va="center", fontsize=8)
    for x in [0.18, 0.38, 0.58, 0.78]:
        ax.annotate("", xy=(x + 0.04, 0.5), xytext=(x, 0.5),
                    arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    plt.title("Provenance-corrected evidential verification", fontsize=11)
    plt.tight_layout()
    plt.savefig(FIGURES / fname, dpi=150)
    plt.close()


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="nli")
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    df = pd.read_parquet(RESULTS / f"predictions.{args.mode}.{args.split}.parquet")
    core = ["naive_edl", "semantic_dedup", "provenance_only", "learned_corrected", "oracle_corrected"]

    fig_line(df, DUP_POINTS, "S", "Dirichlet concentration S",
             "Duplicate count vs evidence mass", f"fig1_duplicate_concentration.{args.mode}.png",
             ["naive_edl", "source_dedup", "semantic_dedup", "learned_corrected", "oracle_corrected"])
    fig_line(df, DUP_POINTS, "p_support", "p(support)",
             "Duplicate count vs support probability", f"fig2_duplicate_psupport.{args.mode}.png", core)
    fig_line(df, IND_POINTS, "S", "Dirichlet concentration S",
             "Independent-evidence count vs evidence mass", f"fig3_independent_concentration.{args.mode}.png",
             ["naive_edl", "semantic_dedup", "learned_corrected", "oracle_corrected"])
    # rare refute: combined p_refute+p_conflict
    df2 = df.copy(); df2["p_rc"] = df2.p_refute + df2.p_conflict
    fig_line(df2, DSR_POINTS, "p_rc", "p(refute)+p(conflict)",
             "Duplicate support + 1 rare refute: conflict retention",
             f"fig4_rare_refute_retention.{args.mode}.png",
             ["naive_edl", "softmax", "semantic_only_dep", "learned_corrected", "oracle_corrected"])
    fig_calibration(df, f"fig5_calibration_by_family.{args.mode}.png")
    fig_method_diagram("fig0_method_diagram.png")
    LOG.info("wrote 6 figures to %s", FIGURES)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
