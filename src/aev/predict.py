"""Generate per-record predictions for every system x local-evidence mode.

Output: a tidy table (one row per record x system x mode) with the fused
Dirichlet concentration S, predictive distribution p (4 states), vacuity,
dissonance, predicted verdict, gold label, perturbation family, and base id.
Everything downstream (metrics, plots, tables) reads this table.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from . import STATE_INDEX, STATES
from .baselines import SYSTEMS
from .schema import StressRecord, read_jsonl, stress_from_dict
from .utils import GRAPHS, RESULTS, get_logger

LOG = get_logger("predict")


def _records(split: str) -> List[StressRecord]:
    return [stress_from_dict(d) for d in read_jsonl(str(GRAPHS / f"stress_graphs.{split}.jsonl"))]


def predict_split(split: str, mode: str, extra_providers: Optional[Dict] = None) -> pd.DataFrame:
    """extra_providers: {system_name: callable(rec, mode)->out dict}."""
    recs = _records(split)
    systems = dict(SYSTEMS)
    if extra_providers:
        systems.update(extra_providers)
    rows = []
    for r in recs:
        gold = r.graph.target.gold_label
        gold_idx = STATE_INDEX[gold]
        for sys_name, fn in systems.items():
            out = fn(r, mode)
            p = np.asarray(out["p"], float)
            rows.append({
                "base_id": r.base_example_id, "family": r.perturbation_family,
                "system": sys_name, "mode": mode, "gold": gold, "gold_idx": gold_idx,
                "S": out["S"], "vacuity": out["vacuity"], "dissonance": out["dissonance"],
                "p_support": p[STATE_INDEX["support"]], "p_refute": p[STATE_INDEX["refute"]],
                "p_insufficient": p[STATE_INDEX["insufficient"]], "p_conflict": p[STATE_INDEX["conflict"]],
                "pred_idx": int(p.argmax()), "n_nodes": len(r.graph.evidence_nodes),
                "dsr_support_count": r.graph.metadata.get("dsr_support_count", np.nan),
            })
    df = pd.DataFrame(rows)
    df["correct"] = (df["pred_idx"] == df["gold_idx"]).astype(int)
    return df


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["gold", "nli"])
    ap.add_argument("--splits", nargs="+", default=["dev", "test"])
    ap.add_argument("--with-learned", action="store_true")
    args = ap.parse_args()

    extra = None
    if args.with_learned:
        from .fusion import fuse_record
        from .learned_dependency import LEAK_FEATS, make_provider, train_and_eval
        # realistic (leakage-free) learned dependency model drives learned_corrected
        res = train_and_eval(max_train_records=4000, drop_feats=LEAK_FEATS, tag="realistic")
        provider = make_provider(res["model"])

        def learned_corrected(rec, mode, _p=provider):
            out = fuse_record(rec, mode, "conflict_aware", dep_provider=_p)
            return {"alpha": out["alpha"], "S": out["S"], "p": out["p"],
                    "vacuity": out["vacuity"], "dissonance": out["dissonance"]}
        extra = {"learned_corrected": learned_corrected}

    for mode in args.modes:
        for split in args.splits:
            df = predict_split(split, mode, extra_providers=extra)
            out = RESULTS / f"predictions.{mode}.{split}.parquet"
            df.to_parquet(out, index=False)
            LOG.info("%s/%s: %d rows over %d systems -> %s",
                     mode, split, len(df), df.system.nunique(), out.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
