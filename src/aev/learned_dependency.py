"""Component 10 - Learned dependency estimator.

Predicts pairwise dependency from realistic pair features (semantic cosine,
lexical overlap, source/document match, explicit parent link, node-type match)
-- NO perturbation family, NO dataset identity, and (for the headline model) NO
gold-derived stance: the `stance_same`/`stance_opp` features are EXCLUDED because
our node stances are derived from the gold verdict, so including them leaks the
answer (see the `with_gold_stance` diagnostic).  The learned `D`/
community predictions then drive the SAME conflict-aware fusion, giving a
*realistic* corrected system to compare against the oracle upper bound.

Reported: dependency-type macro-F1, D MAE, same-community F1, independent-
conflict recall, and downstream fusion delta vs oracle.  Plus no-lineage
(drop parent-link) and no-text (drop cosine/jaccard) ablations.
"""
from __future__ import annotations

import json
from typing import Dict, List, Optional, Tuple

import numpy as np

from .oracle_dependency import UnionFind, oracle_pair_labels
from .projector import PAIR_FEATURE_ORDER, pair_feature_vec
from .schema import StressRecord, read_jsonl, stress_from_dict
from .stress import D_OF
from .utils import ART, GRAPHS, get_logger, set_seed

LOG = get_logger("10_learned_dep")

TYPES = ["exact_duplicate", "derived_summary", "memory_reuse",
         "intermediate_claim_reuse", "same_source", "weakly_related",
         "independent", "independent_conflict"]
TYPE_IDX = {t: i for i, t in enumerate(TYPES)}


def _records(split: str) -> List[StressRecord]:
    return [stress_from_dict(d) for d in read_jsonl(str(GRAPHS / f"stress_graphs.{split}.jsonl"))]


def build_pair_dataset(split: str, max_records: Optional[int] = None,
                       seed: int = 0, drop_feats: Tuple[str, ...] = ()) -> Dict:
    set_seed(seed)
    recs = _records(split)
    if max_records and len(recs) > max_records:
        rng = np.random.RandomState(seed)
        recs = [recs[i] for i in rng.choice(len(recs), max_records, replace=False)]
    keep = [i for i, f in enumerate(PAIR_FEATURE_ORDER) if f not in drop_feats]
    X, yt, yd, ysc, yoi, fam = [], [], [], [], [], []
    for r in recs:
        g = r.graph
        nodes = {n.node_id: n for n in g.evidence_nodes}
        labels = oracle_pair_labels(r)
        for (a, b, t, d, sc, oi) in labels:
            X.append(pair_feature_vec(nodes[a], nodes[b])[keep])
            yt.append(TYPE_IDX.get(t, TYPE_IDX["weakly_related"]))
            yd.append(d); ysc.append(sc); yoi.append(oi)
            fam.append(r.perturbation_family)
    return {"X": np.array(X, dtype=np.float32), "y_type": np.array(yt),
            "y_D": np.array(yd, dtype=np.float32), "y_samecomm": np.array(ysc),
            "y_oppind": np.array(yoi), "family": np.array(fam), "feat_keep": keep}


class LearnedDep:
    """Bundle of sklearn heads: dependency type, same-community, D regressor."""
    def __init__(self, feat_keep: List[int]):
        self.feat_keep = feat_keep

    def fit(self, ds: Dict):
        from sklearn.linear_model import LogisticRegression, Ridge
        Xs = ds["X"]
        # class_weight balanced helps the rare independent_conflict / same_source classes
        self.clf_type = LogisticRegression(max_iter=2000, C=2.0, class_weight="balanced")
        self.clf_type.fit(Xs, ds["y_type"])
        self.clf_comm = LogisticRegression(max_iter=2000, C=2.0, class_weight="balanced")
        self.clf_comm.fit(Xs, ds["y_samecomm"])
        self.reg_D = Ridge(alpha=1.0)
        self.reg_D.fit(Xs, ds["y_D"])
        self.classes_type = self.clf_type.classes_
        return self

    def predict_type(self, X):
        return self.clf_type.predict(X)

    def predict_samecomm(self, X):
        return self.clf_comm.predict(X)

    def predict_D(self, X):
        return np.clip(self.reg_D.predict(X), 0.0, 1.0)


def _feat(ni, nj, keep):
    return pair_feature_vec(ni, nj)[keep]


def make_provider(model: LearnedDep):
    """Returns callable(rec)->dep_info compatible with fusion.fuse_record."""
    keep = model.feat_keep

    def provider(rec: StressRecord) -> Dict:
        g = rec.graph
        nodes = g.evidence_nodes
        ids = [n.node_id for n in nodes]
        n = len(ids)
        D = np.eye(n)
        uf = UnionFind(ids)
        conflict = False
        if n >= 2:
            feats, pairs = [], []
            for i in range(n):
                for j in range(i + 1, n):
                    feats.append(_feat(nodes[i], nodes[j], keep)); pairs.append((i, j))
            F = np.array(feats, dtype=np.float32)
            same = model.predict_samecomm(F)
            dpred = model.predict_D(F)
            types = model.predict_type(F)
            for (i, j), sc, dd, tp in zip(pairs, same, dpred, types):
                D[i, j] = D[j, i] = dd
                if sc == 1:
                    uf.union(ids[i], ids[j])
                if TYPES[tp] == "independent_conflict":
                    conflict = True
        idx = {nid: i for i, nid in enumerate(ids)}
        comms = [[idx[x] for x in grp] for grp in uf.groups()]
        comms_ids = [[ids[i] for i in c] for c in comms]
        # `conflict_flag` is informational only (predicted independent_conflict);
        # the conflict-aware fusion derives conflict mass from pooled EVIDENCE, so
        # this provider never injects a gold-stance signal.
        return {"ids": ids, "D": D, "dtype": {}, "communities": comms_ids,
                "conflict_flag": bool(conflict), "n_communities": len(comms_ids)}

    return provider


def evaluate_pairs(model: LearnedDep, ds: Dict) -> Dict:
    from sklearn.metrics import f1_score, recall_score
    X = ds["X"]
    yt_pred = model.predict_type(X)
    sc_pred = model.predict_samecomm(X)
    d_pred = model.predict_D(X)
    oi_true = ds["y_oppind"]
    # independent-conflict recall: among true opp-independent pairs, fraction predicted independent_conflict
    ic_mask = oi_true == 1
    ic_recall = float((yt_pred[ic_mask] == TYPE_IDX["independent_conflict"]).mean()) if ic_mask.sum() else float("nan")
    return {
        "type_macro_f1": float(f1_score(ds["y_type"], yt_pred, average="macro", zero_division=0)),
        "same_community_f1": float(f1_score(ds["y_samecomm"], sc_pred, zero_division=0)),
        "D_mae": float(np.abs(d_pred - ds["y_D"]).mean()),
        "independent_conflict_recall": ic_recall,
        "n_pairs": int(len(X)),
    }


def train_and_eval(max_train_records: int = 4000, drop_feats: Tuple[str, ...] = (),
                   tag: str = "full") -> Dict:
    LOG.info("[%s] building train pairs (drop=%s)...", tag, drop_feats or "none")
    tr = build_pair_dataset("train", max_records=max_train_records, drop_feats=drop_feats)
    model = LearnedDep(tr["feat_keep"]).fit(tr)
    te = build_pair_dataset("test", max_records=1500, drop_feats=drop_feats)
    metrics = evaluate_pairs(model, te)
    metrics["tag"] = tag
    metrics["dropped_features"] = list(drop_feats)
    LOG.info("[%s] pair metrics: %s", tag, {k: round(v, 4) if isinstance(v, float) else v
                                            for k, v in metrics.items() if k not in ("tag", "dropped_features")})
    return {"model": model, "metrics": metrics}


def _downstream_delta(model: LearnedDep, mode: str = "nli") -> Dict:
    """Run conflict-aware fusion with the learned provider vs oracle over test;
    report whether the learned dependencies retain the oracle-fusion benefit."""
    import pandas as pd

    from . import metrics as M
    from .fusion import fuse_record
    from .oracle_dependency import build as oracle_build
    prov = make_provider(model)
    recs = _records("test")
    rows = []
    for r in recs:
        for name, dp in (("learned", prov), ("oracle", oracle_build)):
            out = fuse_record(r, mode, "conflict_aware", dep_provider=dp)
            p = out["p"]
            rows.append({"base_id": r.base_example_id, "family": r.perturbation_family,
                         "system": name, "S": out["S"], "p_support": p[0], "p_refute": p[1],
                         "p_insufficient": p[2], "p_conflict": p[3], "pred_idx": int(p.argmax())})
    df = pd.DataFrame(rows)
    res = {}
    for name in ("learned", "oracle"):
        sub = df[df.system == name]
        res[name] = {
            "inflation_slope": float(np.mean(M.inflation_slope(sub))),
            "independent_slope": float(np.mean(M.independent_slope(sub))),
            "conflict_preservation_rate": M.conflict_preservation_rate(sub),
            "copy_invariance_S": float(np.mean(M.copy_invariance(sub))),
        }
    return res


# stance_same/stance_opp are derived from gold-consistent stance labels, so they
# are EXCLUDED from the realistic learned model (they would leak the verdict).
LEAK_FEATS = ("stance_same", "stance_opp")


def main() -> int:
    import json
    from .utils import RESULTS
    results = {"pair_metrics": {}, "ablations": {}, "downstream": {}}
    # HEADLINE realistic model: leakage-free features (drop gold-derived stance).
    realistic = train_and_eval(max_train_records=4000, drop_feats=LEAK_FEATS, tag="realistic")
    results["pair_metrics"]["realistic"] = realistic["metrics"]
    # ablations relative to the realistic feature set
    for tag, drop in (("no_lineage", LEAK_FEATS + ("parent_link",)),
                      ("no_text", LEAK_FEATS + ("cos", "jac"))):
        r = train_and_eval(max_train_records=4000, drop_feats=drop, tag=tag)
        results["ablations"][tag] = r["metrics"]
    # leakage diagnostic: WITH gold-derived stance features (over-optimistic)
    leaky = train_and_eval(max_train_records=4000, drop_feats=(), tag="with_gold_stance")
    results["ablations"]["with_gold_stance"] = leaky["metrics"]
    LOG.info("computing downstream fusion delta (realistic learned vs oracle)...")
    results["downstream"] = _downstream_delta(realistic["model"], mode="nli")
    (RESULTS / "learned_dependency.json").write_text(json.dumps(results, indent=2))
    LOG.info("downstream: %s", {k: {kk: round(vv, 3) for kk, vv in v.items()}
                                for k, v in results["downstream"].items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
