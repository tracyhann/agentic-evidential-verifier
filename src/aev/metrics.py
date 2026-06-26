"""Component 08 - metric primitives operating on the predictions table."""
from __future__ import annotations

from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd

from . import STATE_INDEX
from .edl import brier_score, ece, nll

PCOLS = ["p_support", "p_refute", "p_insufficient", "p_conflict"]


def slope(xs: np.ndarray, ys: np.ndarray) -> float:
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    if len(xs) < 2 or np.allclose(xs, xs[0]):
        return 0.0
    A = np.vstack([xs, np.ones_like(xs)]).T
    m, _ = np.linalg.lstsq(A, ys, rcond=None)[0]
    return float(m)


def calib_block(df: pd.DataFrame) -> Dict[str, float]:
    """ECE/Brier/NLL/accuracy over a sub-frame (rows already filtered)."""
    if len(df) == 0:
        return {"ece": float("nan"), "brier": float("nan"), "nll": float("nan"),
                "acc": float("nan"), "n": 0}
    p = df[PCOLS].to_numpy()
    y = df["gold_idx"].to_numpy().astype(int)
    return {"ece": ece(p, y), "brier": brier_score(p, y), "nll": nll(p, y),
            "acc": float((p.argmax(1) == y).mean()), "n": int(len(df))}


# ---- per-system structural metrics ------------------------------------------

DUP_POINTS = {"clean_single": 1, "duplicate_x2": 2, "duplicate_x5": 5, "duplicate_x10": 10}
IND_POINTS = {"clean_single": 0, "independent_support": 1, "independent_support_x2": 2,
              "independent_support_x5": 5, "independent_support_x10": 10}
DSR_POINTS = {"dsr_k1": 1, "dsr_k2": 2, "dsr_k4": 4, "duplicate_support_plus_rare_refute": 8}


def _per_base_slope(sub: pd.DataFrame, points: Dict[str, int], ycol: str) -> List[float]:
    """For each base_id, fit slope of ycol vs the integer point of its family."""
    sub = sub[sub.family.isin(points)].copy()
    sub["x"] = sub.family.map(points)
    out = []
    for _, g in sub.groupby("base_id"):
        g = g.sort_values("x")
        if g.x.nunique() >= 2:
            out.append(slope(g.x.to_numpy(), g[ycol].to_numpy()))
    return out


def copy_invariance(sub: pd.DataFrame, ycol: str = "S") -> List[float]:
    """Per base: mean_k |y(duplicate_xk) - y(clean_single)|."""
    fams = ["duplicate_x2", "duplicate_x5", "duplicate_x10"]
    errs = []
    for bid, g in sub.groupby("base_id"):
        gg = g.set_index("family")
        if "clean_single" not in gg.index:
            continue
        base = gg.loc["clean_single", ycol]
        d = [abs(gg.loc[f, ycol] - base) for f in fams if f in gg.index]
        if d:
            errs.append(float(np.mean(d)))
    return errs


DERIV_FAMS = ["paraphrase_duplicate", "memory_summary",
              "intermediate_claim_reuse", "untagged_paraphrase"]


def derivative_inflation(sub: pd.DataFrame) -> List[float]:
    """Per base: mean over derivative families of |S(family) - S(clean)|.
    Exposes systems that miss paraphrase/memory/untagged lineage."""
    errs = []
    for _, g in sub.groupby("base_id"):
        gg = g.set_index("family")
        if "clean_single" not in gg.index:
            continue
        base = gg.loc["clean_single", "S"]
        d = [abs(gg.loc[f, "S"] - base) for f in DERIV_FAMS if f in gg.index]
        if d:
            errs.append(float(np.mean(d)))
    return errs


def inflation_slope(sub: pd.DataFrame) -> List[float]:
    return _per_base_slope(sub, DUP_POINTS, "S")


def independent_slope(sub: pd.DataFrame) -> List[float]:
    return _per_base_slope(sub, IND_POINTS, "S")


def rare_refute_curve(sub: pd.DataFrame) -> Dict[int, float]:
    """Mean (p_refute + p_conflict) at each duplicate-support count."""
    out = {}
    for fam, k in DSR_POINTS.items():
        f = sub[sub.family == fam]
        if len(f):
            out[k] = float((f.p_refute + f.p_conflict).mean())
    return out


def conflict_preservation_rate(sub: pd.DataFrame) -> float:
    """Fraction of the strongest conflict stress (k=8) where the system does NOT
    predict confident support, i.e. refute/conflict mass beats support mass."""
    f = sub[sub.family == "duplicate_support_plus_rare_refute"]
    if len(f) == 0:
        return float("nan")
    keep_conflict = (f.p_refute + f.p_conflict) >= f.p_support
    return float(keep_conflict.mean())


def overconfident_support_rate(sub: pd.DataFrame) -> float:
    f = sub[sub.family == "duplicate_support_plus_rare_refute"]
    if len(f) == 0:
        return float("nan")
    return float(((f.pred_idx == STATE_INDEX["support"]) & (f.p_support > 0.5)).mean())


# ---- bootstrap ---------------------------------------------------------------

def bootstrap_ci(values: List[float], n_boot: int = 1000, seed: int = 0,
                 alpha: float = 0.05) -> Tuple[float, float, float]:
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.RandomState(seed)
    means = [v[rng.randint(0, len(v), len(v))].mean() for _ in range(n_boot)]
    return float(v.mean()), float(np.percentile(means, 100 * alpha / 2)), \
        float(np.percentile(means, 100 * (1 - alpha / 2)))


def paired_bootstrap_diff(a: Dict[str, float], b: Dict[str, float],
                          n_boot: int = 1000, seed: int = 0) -> Tuple[float, float, float, float]:
    """Paired (by base_id) bootstrap of mean(a - b). a,b: base_id->value."""
    keys = [k for k in a if k in b and not (np.isnan(a[k]) or np.isnan(b[k]))]
    if not keys:
        return float("nan"), float("nan"), float("nan"), float("nan")
    diffs = np.array([a[k] - b[k] for k in keys])
    rng = np.random.RandomState(seed)
    boots = [diffs[rng.randint(0, len(diffs), len(diffs))].mean() for _ in range(n_boot)]
    lo, hi = np.percentile(boots, 2.5), np.percentile(boots, 97.5)
    pval = 2 * min((np.array(boots) <= 0).mean(), (np.array(boots) >= 0).mean())
    return float(diffs.mean()), float(lo), float(hi), float(pval)


def per_base_metric(sub: pd.DataFrame, fn: Callable[[pd.DataFrame], List[float]]) -> Dict[str, float]:
    """Map base_id -> scalar metric (for paired bootstrap). fn returns list aligned
    to groupby base order is not stable, so compute per-group explicitly."""
    out = {}
    for bid, g in sub.groupby("base_id"):
        vals = fn(g)
        if vals:
            out[bid] = float(np.mean(vals))
    return out
