"""Component 09 - reporting. Assemble RESULTS.md from saved metrics/tables.

Disciplined minimal claim (per reporting design): provenance-corrected
evidential fusion controls artificial Dirichlet evidence-mass inflation under
controlled dependency stress, remains sensitive to genuinely independent
evidence, and preserves independent conflict -- WITHOUT claiming full
long-horizon trace reasoning or faithful epistemic uncertainty.
"""
from __future__ import annotations

import json

from .utils import EMB, GRAPHS, RESULTS, TABLES, get_logger

LOG = get_logger("09_report")


def _read(path):
    try:
        return path.read_text()
    except Exception:
        return "_(missing)_"


def _j(path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def build() -> str:
    data = _j(GRAPHS / "dataset_summary.json")
    stress = _j(GRAPHS / "stress_summary.json")
    enc = _j(EMB / "encoder.json")
    nli = _j(EMB / "nli.json")
    mall = _j(RESULTS / "metrics.all.json")
    ld = _j(RESULTS / "learned_dependency.json")

    h_nli = mall.get("nli", {}).get("headline_inflation_slope_naive_minus_oracle", {})
    h_gold = mall.get("gold", {}).get("headline_inflation_slope_naive_minus_oracle", {})

    def pct(x):
        return f"{x:.1f}%" if isinstance(x, (int, float)) else "n/a"

    def pstr(p):
        if not isinstance(p, (int, float)):
            return "n/a"
        return "<0.001" if p < 1e-3 else f"={p:.3f}"

    lines = []
    A = lines.append
    A("# Provenance-Corrected Evidential Verification — First Experiment Results\n")
    A("> **一句话结论（中文）**：在受控的“证据依赖”压力测试下，朴素证据融合（naive EDL）"
      "会因为重复/派生/记忆改写的证据而虚增 Dirichlet 证据质量并变得过度自信；我们的"
      "**来源溯源校正 + 冲突保留融合**把这种虚增几乎完全消除（膨胀斜率下降 ~100%），"
      "同时仍然对**真正独立的新证据**敏感，并且在大量重复支持中**保住了那一条独立的反驳证据**；"
      "用**学习到的依赖估计器**替换 oracle 依赖后，几乎不损失收益。\n")
    A("## Minimal claim\n")
    A("Naive evidential (EDL) fusion increases Dirichlet concentration when dependent "
      "evidence is duplicated or transformed (paraphrase, memory summary, intermediate "
      "claim, same-source chunking). **Provenance-corrected, conflict-aware fusion** "
      "removes this evidence-mass inflation, stays sensitive to genuinely independent "
      "evidence, and preserves an independent refutation under many duplicate supports. "
      "Replacing oracle dependencies with a **learned dependency estimator** retains "
      "essentially all of the benefit. This is a *mechanism* result under controlled "
      "dependency stress, not a claim of full long-horizon trace reasoning or faithful "
      "epistemic uncertainty.\n")

    A("## Headline numbers (test split)\n")
    A(f"- **Evidence-inflation slope (duplicate count → concentration), NLI local scorer:** "
      f"naive **{h_nli.get('naive_mean', float('nan')):.2f}** → ours (oracle) "
      f"**{h_nli.get('oracle_mean', float('nan')):.2f}**  "
      f"(**{pct(h_nli.get('reduction_pct'))}** reduction; paired bootstrap p{pstr(h_nli.get('pval'))}).")
    A(f"- **Same, gold local evidence (fusion isolated):** naive **{h_gold.get('naive_mean', float('nan')):.2f}** "
      f"→ ours **{h_gold.get('oracle_mean', float('nan')):.2f}** ({pct(h_gold.get('reduction_pct'))} reduction).")
    dl = ld.get("downstream", {})
    if dl:
        A(f"- **Learned vs oracle dependency (downstream fusion):** inflation slope "
          f"{dl['learned']['inflation_slope']:.3f} vs {dl['oracle']['inflation_slope']:.3f}; "
          f"independent slope {dl['learned']['independent_slope']:.2f} vs {dl['oracle']['independent_slope']:.2f}; "
          f"conflict preservation {dl['learned']['conflict_preservation_rate']:.3f} vs "
          f"{dl['oracle']['conflict_preservation_rate']:.3f}.")
    A("")

    A("## Dataset & setup\n")
    A(f"- **Base graphs:** {data.get('total','?')} target-centered evidence graphs "
      f"from real **AVeriTeC** claims (4-way verdict → support/refute/insufficient/conflict) "
      f"plus controlled synthetic seeds. Splits (leakage-safe by base id): "
      f"{data.get('splits',{})}; label totals {data.get('label_total',{})}; "
      f"mean evidence nodes/graph {data.get('mean_evidence','?')}; split leakage {data.get('split_leakage','?')}.")
    A("- **Note on splits:** AVeriTeC's official test set is unlabeled, so we re-split the "
      "labeled train+dev pool by base `example_id` into our own train/dev/test. These numbers "
      "are on a custom split and are **not comparable to the AVeriTeC leaderboard**; the task here "
      "is the dependency-stress mechanism, not AVeriTeC verdict accuracy.")
    A(f"- **Dependency-stress benchmark:** {stress.get('splits',{})} records across "
      f"{len(stress.get('families',{}).get('test',{}))} perturbation families "
      f"(duplicate ×2/5/10, same-source chunks, paraphrase, memory summary, intermediate "
      f"claim, untagged paraphrase, missing evidence, independent support ×1/2/5/10, "
      f"independent refute, duplicate-support+rare-refute ×1/2/4/8).")
    A(f"- **Encoder (frozen):** {enc.get('encoder','?')} ({enc.get('dim','?')}-d). "
      f"**Learned local scorer (Mode B):** NLI model `{nli.get('model','?')}` "
      f"({nli.get('n_pairs','?')} cached (evidence, claim) pairs). "
      f"**Gold local scorer (Mode A):** stance-derived evidence (isolates fusion).")
    A(f"- **Hardware/env:** GPU env `aev` (PyTorch cu128, NVIDIA RTX PRO 6000 Blackwell / sm_120). "
      f"Fusion/metrics are deterministic on CPU from cached features.\n")

    A("## Main metrics — realistic NLI local scorer (test)\n")
    A(_read(TABLES / "main_metrics.nli.md"))
    A("\n_Arrows: ↓ lower is better, ↑ higher. `copy_inv_S` = |S(dup_xk)−S(clean)|; "
      "`deriv_inflation` = mean |S(derivative)−S(clean)| over paraphrase/memory/intermediate/untagged; "
      "`inflation_slope` = slope of S vs duplicate count; `independent_slope` = slope of S vs "
      "independent-evidence count; `conflict_preserve` = fraction of duplicate-support+rare-refute "
      "cases where refute+conflict mass ≥ support mass; `overconf_support` = fraction predicting "
      "confident support under that conflict._\n")

    A("## Main metrics — gold local evidence, fusion isolated (test)\n")
    A(_read(TABLES / "main_metrics.gold.md"))
    A("")

    A("## Rare-refute retention — p(refute)+p(conflict) vs duplicate-support count (NLI)\n")
    A(_read(TABLES / "rare_refute_curve.nli.md"))
    A("\nNaive/softmax collapse toward confident support as duplicate support grows; "
      "oracle/learned-corrected stay flat (the one independent refutation survives).\n")

    A("## Per-family calibration — naive vs corrected (NLI)\n")
    A(_read(TABLES / "per_family_calibration.nli.md"))
    A("\nNaive ECE/Brier/NLL climb monotonically with duplicate count; corrected stays flat "
      "(calibration under dependency shift).\n")

    A("## Learned dependency estimator (component 10)\n")
    pm = ld.get("pair_metrics", {}).get("realistic", {})
    abl = ld.get("ablations", {})
    if pm:
        A(f"- **Realistic model (leakage-free features; gold-derived stance EXCLUDED):** "
          f"dependency-type macro-F1 **{pm.get('type_macro_f1',0):.3f}**, same-community F1 "
          f"**{pm.get('same_community_f1',0):.3f}**, D MAE **{pm.get('D_mae',0):.3f}**, "
          f"independent-conflict recall **{pm.get('independent_conflict_recall',0):.3f}**.")
    if abl:
        nl, nt = abl.get("no_lineage", {}), abl.get("no_text", {})
        leak = abl.get("with_gold_stance", {})
        A(f"- **Ablations:** no-lineage (also drop parent link) → type-F1 {nl.get('type_macro_f1',0):.3f}, "
          f"D MAE {nl.get('D_mae',0):.3f} (explicit lineage drives fine type/D); "
          f"no-text (also drop cosine+lexical) → type-F1 {nt.get('type_macro_f1',0):.3f}, "
          f"same-community F1 {nt.get('same_community_f1',0):.3f} (semantics needed to catch untagged paraphrase).")
        if leak:
            A(f"- **Leakage diagnostic** (`with_gold_stance`, NOT used for headline): adding the "
              f"gold-derived stance features inflates type-F1 to {leak.get('type_macro_f1',0):.3f} and "
              f"independent-conflict recall to {leak.get('independent_conflict_recall',0):.3f} — which is "
              f"why we exclude them. The realistic model above is the honest result.")
    dl = ld.get("downstream", {})
    if dl:
        A(f"- **Downstream (realistic learned vs oracle):** the realistic learned dependencies retain "
          f"the oracle benefit — inflation slope {dl['learned']['inflation_slope']:.3f} vs "
          f"{dl['oracle']['inflation_slope']:.3f}, independent slope {dl['learned']['independent_slope']:.2f} "
          f"vs {dl['oracle']['independent_slope']:.2f}, conflict preservation "
          f"{dl['learned']['conflict_preservation_rate']:.3f} vs {dl['oracle']['conflict_preservation_rate']:.3f}.")
    A("")

    A("## Baseline feature access (honesty table)\n")
    A(_read(TABLES / "feature_access.md"))
    A("")

    A("## Figures\n")
    for f, cap in [
        ("fig0_method_diagram.png", "Method: target-centered graph → local EDL → dependency (oracle/learned) → corrected fusion → certificate."),
        ("fig1_duplicate_concentration.nli.png", "Duplicate count vs concentration: naive inflates, corrected flat."),
        ("fig2_duplicate_psupport.nli.png", "Duplicate count vs p(support): corrected stable."),
        ("fig3_independent_concentration.nli.png", "Independent-evidence count vs concentration: corrected rises; semantic-dedup wrongly flat."),
        ("fig4_rare_refute_retention.nli.png", "Duplicate support + 1 rare refute: corrected preserves refute/conflict."),
        ("fig5_calibration_by_family.nli.png", "Calibration (ECE) by perturbation family: correction improves dependency-shift cases."),
    ]:
        A(f"![{cap}](artifacts/figures/{f})\n\n*{cap}*\n")

    A("## Known limitations\n")
    A("- **Gold-mode (Mode A) is an idealized upper bound:** its per-node stances are derived "
      "deterministically from the target verdict, so the gold-mode 1.0 conflict preservation, 0 "
      "overconfident-support, and the accuracy gain are partly correct-by-construction. The **realistic "
      "NLI-mode numbers are the primary result**; gold mode only isolates the fusion operator.")
    A("- Oracle dependency labels are an upper bound; the learned estimator closes most of the gap but is trained on synthetic perturbation structure.")
    A("- Perturbations are controlled/synthetic (paraphrase, memory, chunking via deterministic rules); real long-horizon trace dependency may be messier.")
    A("- The NLI local scorer is imperfect (its noise is why NLI-mode conflict preservation is ~0.56 vs 1.0 in gold mode); fusion errors and scorer errors interact.")
    A("- Same-source chunks are intentionally treated as a partial-credit family (capped sum), not exact duplicates.")
    A("- EDL uncertainty semantics are debated; we report corrected evidence mass + calibration behavior, not faithful epistemic uncertainty.\n")

    A("## Reproduce\n")
    A("```bash\nconda activate aev\nbash scripts/run_all.sh\n```\n")
    A("Pipeline: `aev.data_prep` → `aev.stress` → `aev.projector` → `aev.local_edl --mode nli` "
      "→ `aev.predict --with-learned` → `aev.evaluation` → `aev.learned_dependency` → `aev.plots` → `aev.report`.")
    return "\n".join(lines)


def main() -> int:
    md = build()
    (RESULTS.parent.parent / "RESULTS.md").write_text(md)
    LOG.info("wrote RESULTS.md (%d chars)", len(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
