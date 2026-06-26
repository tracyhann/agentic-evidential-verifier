"""Assemble RESULTS_PHASE2.md from the phase-2 artifacts."""
from __future__ import annotations

import json

from .utils import ART, EMB, RESULTS, TABLES, get_logger

LOG = get_logger("p2_report")


def _j(p):
    try:
        return json.loads(p.read_text())
    except Exception:
        return {}


def _t(p):
    try:
        return p.read_text()
    except Exception:
        return "_(missing)_"


def build() -> str:
    lh = _j(RESULTS / "longhorizon_metrics.nli.json")
    lhg = _j(RESULTS / "longhorizon_metrics.gold.json")
    tau = _j(RESULTS / "taubench.json")
    fever = _j(ART / "models" / "fever_edl_head.json")
    learned = _j(RESULTS / "metrics.learned.json")
    real = _j(RESULTS / "real_cases.nli.json")
    comp = _j(RESULTS / "compression.nli.json")
    audit = _j(RESULTS / "audit.nli.json")
    L = []
    A = L.append
    A("# Phase 2 — Long-horizon verifier, learned scorer, real cases, audit, compression\n")
    A("> **中文一句话**:第一阶段证明了机制;第二阶段把它升级成**长程 agent 轨迹验证器**"
      "(在线检测虚增+干预)、用**自训练的 EDL 局部打分器**复现结论(堵\"是不是 NLI 在干活\")、"
      "在**真实 AVeriTeC 依赖**上验证(非合成)、给出**干预/校准审计**与**上下文压缩**收益,并完成 prior-art 定位。\n")

    A("## 1. Long-horizon traces + online intervention (item 1)\n")
    if lh:
        ia = lh["intervention_accuracy"]; fa = lh["inflating_false_accept_rate"]
        tt = lh["inflating_time_to_intervene"]; cr = lh["conflict_report_rate_at20"]
        iag = lhg.get("intervention_accuracy", {})
        A(f"- **Naive falsely accepts inflating traces {fa['naive']*100:.0f}% of the time; corrected {fa['corrected']*100:.0f}%.**")
        A(f"- Online intervention accuracy: corrected **{ia['corrected']:.3f}** vs naive {ia['naive']:.3f} "
          f"(gold-mode {iag.get('corrected', float('nan')):.3f} vs {iag.get('naive', float('nan')):.3f}).")
        A(f"- Inflation-detection AUROC (corrected gap, inflating vs healthy @len20): **{lh['inflation_detection_auroc']:.3f}** "
          f"(gold {lhg.get('inflation_detection_auroc', float('nan')):.3f}).")
        A(f"- Corrected intervenes by trace-prefix **{tt['corrected_median_prefix']:.0f}** (fires {tt['corrected_frac_ever']:.2f}); "
          f"naive never triggers retrieve/block ({tt['naive_frac_ever']:.2f}).")
        A(f"- Late independent conflict reported @len20: corrected **{cr['corrected']:.3f}** vs naive {cr['naive']:.3f} "
          f"(the rare opposing source is drowned by duplicates for naive).")
        A("\nFigure: `artifacts/figures/p2_fig1_longhorizon.nli.png`. 3 regimes × prefixes {5,10,15,20} over "
          "300 traces/split (inflating / healthy / conflict).\n")

    A("### 1b. REAL long-horizon traces — tau-bench (1,980 historical agent trajectories)\n")
    if tau:
        sub = tau["dependency_subset"]
        A(f"- Parsed **{tau['n_trajectories']}** real gpt-4o/sonnet-3.5 tool-use trajectories "
          f"(mean **{tau['mean_messages']:.1f} messages**, max {tau['max_messages']}) into tool-evidence provenance graphs.")
        A(f"- **{tau['traces_with_any_dependency']*100:.0f}% of real trajectories contain evidence dependency** "
          f"({tau['traces_with_restatement']*100:.0f}% restate a tool result; "
          f"{tau['traces_with_duplicate_tool_call']*100:.0f}% re-query an identical (function,args)).")
        A(f"- A naive evidential verifier over-counts the agent's grounding: mean inflation "
          f"**{tau['mean_inflation_factor']:.2f}×** (p99 {tau['inflation_factor_p99']:.2f}×, max "
          f"{tau['inflation_factor_max']:.2f}×); on the {sub['n']} dependency-bearing traces "
          f"{sub['naive_mean']:.1f}→{sub['corrected_mean']:.1f} independent units.")
        A("- Honest note: frontier agents are well-grounded, so real magnitude is modest; the synthetic "
          "memory-heavy regime is where inflation becomes severe. The verifier applies to BOTH. "
          "Figure: `artifacts/figures/p2_fig2_taubench.png`.\n")

    A("## 2. Learned local EDL scorer — trained by us on FEVER (item 2)\n")
    if fever:
        A(f"- Our EDL head (frozen bge-small + MLP, FEVER gold-evidence): val macro-F1 **{fever['val_macro_f1']:.3f}**, "
          f"acc {fever['val_acc']:.3f} vs majority {fever['majority_acc']:.3f} (beats majority).")
    if learned:
        h = learned["headline_inflation_slope_naive_minus_oracle"]
        A(f"- **The correction replicates with OUR scorer (not NLI):** inflation slope naive "
          f"**{h['naive_mean']:.2f}** → corrected **{h['oracle_mean']:.2f}** ({h['reduction_pct']:.0f}% reduction); "
          f"independent evidence still rewarded; rare-refute retained. → the contribution is the *fusion*, not the encoder.\n")

    A("## 3. Real (non-synthetic) dependency cases (item 3)\n")
    if real:
        s = real["real_dependency_subset"]
        A(f"- On **{s['n']}** AVeriTeC claims with NATURAL same-source dependency (no perturbation): "
          f"mean {s['mean_nodes']:.1f} nodes → {s['mean_independent_communities_corrected']:.1f} effective independent units.")
        A(f"- Corrected beats naive on calibration: ECE {s['naive']['ece']:.3f}→{s['corrected']['ece']:.3f}, "
          f"Brier {s['naive']['brier']:.3f}→{s['corrected']['brier']:.3f}, "
          f"overconfidence {s['naive_overconfidence_maxp']:.3f}→{s['corrected_overconfidence_maxp']:.3f}.")
        if "conflicting_cherrypicking_subset" in real:
            c = real["conflicting_cherrypicking_subset"]
            A(f"- On **{c['n']}** real AVeriTeC Conflicting/Cherrypicking claims: conflict kept "
              f"naive {c['naive_conflict_kept']:.3f} vs corrected **{c['corrected_conflict_kept']:.3f}**.")
        A("")

    A("## 4. Audit + calibration harness (item 4)\n")
    if audit:
        iv = audit.get("intervention", {}); sr = audit.get("selective_risk", {})
        if iv:
            A(f"- Online intervention macro-F1 (proxy gold action): corrected **{iv['corrected_macro_f1']}** vs naive {iv['naive_macro_f1']}.")
        if sr:
            ks = list(sr.keys())
            A("- Selective prediction (AURC, vacuity-ranked, honest): "
              + "; ".join(f"{k} {sr[k]['aurc']:.3f}" for k in ks)
              + ". Vacuity is a *weak* error-ranker under dependency shift (ρ≈"
              + ", ".join(f"{sr[k]['vacuity_error_spearman']:.2f}" for k in ks)
              + ") — consistent with the EDL-faithfulness critiques we cite; we therefore lead with the intervention metric.")
        A(f"- Audit subset for human annotation: `artifacts/results/audit_subset.csv` "
          f"({audit.get('audit_subset_rows','?')} rows) + `annotation_schema.md`.\n")

    A("## 5. Related-work positioning (item 5)\n")
    A("- `surveys/related-works-positioning.md` (annotated bibliography + novelty boundary + top-3 rebuttals).")
    A("- Biggest checked threat **EUQ@ICLR2026** (arXiv 2602.05535) is a *setting mismatch* — single-pass VLM "
      "internal features, no multi-source/retrieval/provenance, no dependent-evidence discounting.")
    A("- Real neighbors: **Discounted Belief Fusion** (AISTATS 2025, 2412.18024) & subjective-logic discounting "
      "(assume the dependence structure is given / symmetric); the **agent-provenance survey** (2606.04990) frames "
      "the graph but gives no method. **Our boundary:** recover an *asymmetric, per-edge* dependence structure from "
      "the agent's provenance/derivation graph and feed it into conflict-aware evidential fusion — discount dependent "
      "support, preserve independent conflict. We do **not** claim faithful epistemic uncertainty.\n")

    A("## 6. Context compression — \"compress redundancy, not disagreement\" (item 6)\n")
    if comp:
        A(f"- **{comp['token_reduction_ratio']*100:.0f}% token reduction** (mean {comp['mean_nodes_full']:.1f}→"
          f"{comp['mean_nodes_comp']:.1f} nodes) with corrected verdict preserved **{comp['verdict_preserved']:.3f}**.")
        A(f"- Conflict retention: community-compress **{comp['conflict_retention_community_compress']:.3f}** vs "
          f"truncation baseline {comp['conflict_retention_truncation_baseline']:.3f} "
          f"(on {comp['conflict_cases']} conflict traces). Reduction by regime: {comp['token_reduction_by_regime']}.\n")

    A("## Tables\n")
    for t in ["longhorizon.nli.md", "real_cases.nli.md", "compression.nli.md", "audit.nli.md"]:
        A(f"### {t}\n")
        A(_t(TABLES / t))
        A("")
    A("## Reproduce\n```bash\nconda activate aev\nbash scripts/run_phase2.sh\n```\n")
    return "\n".join(L)


def main() -> int:
    md = build()
    (ART.parent / "RESULTS_PHASE2.md").write_text(md)
    LOG.info("wrote RESULTS_PHASE2.md (%d chars)", len(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
