"""Evidential / Dirichlet math + calibration metrics over the K=4 state space.

Follows the standard EDL move (Sensoy et al., NeurIPS 2018; Josang subjective
logic): non-negative evidence -> Dirichlet concentration `alpha = 1 + e`, with
predictive probability `p = alpha / S` and vacuity `K / S`.  These are the
measured objects the first experiment reports (evidence mass + calibration),
NOT a claim of faithful epistemic uncertainty.
"""
from __future__ import annotations

from typing import Dict

import numpy as np

from . import K_STATES, STATES


def softplus_np(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def alpha_from_evidence(e: np.ndarray) -> np.ndarray:
    """e: (..., K) non-negative -> alpha = 1 + e."""
    return 1.0 + np.asarray(e, dtype=float)


def dirichlet_stats(alpha: np.ndarray) -> Dict[str, np.ndarray]:
    """alpha: (..., K) -> dict of S, p, vacuity."""
    alpha = np.asarray(alpha, dtype=float)
    S = alpha.sum(axis=-1)
    p = alpha / S[..., None]
    vacuity = K_STATES / S
    return {"S": S, "p": p, "vacuity": vacuity}


def vacuity(alpha: np.ndarray) -> np.ndarray:
    return K_STATES / np.asarray(alpha, float).sum(axis=-1)


def prob(alpha: np.ndarray) -> np.ndarray:
    alpha = np.asarray(alpha, float)
    return alpha / alpha.sum(axis=-1, keepdims=True)


def concentration(alpha: np.ndarray) -> np.ndarray:
    return np.asarray(alpha, float).sum(axis=-1)


def dissonance(alpha: np.ndarray) -> np.ndarray:
    """Subjective-logic dissonance: belief-conflict among the evidence masses.

    b_k = e_k / S = (alpha_k - 1)/S.  diss = sum_k b_k * (sum_{j!=k} b_j Bal(b_j,b_k))
                                              / (sum_{j!=k} b_j)
    with relative mass balance Bal(a,b) = 1 - |a-b|/(a+b).  High when mass is
    split across mutually exclusive states (e.g. independent support vs refute).
    """
    alpha = np.asarray(alpha, float)
    e = np.clip(alpha - 1.0, 0.0, None)
    S = alpha.sum(axis=-1, keepdims=True)
    b = e / S  # (..., K)
    K = b.shape[-1]
    out = np.zeros(b.shape[:-1])
    for k in range(K):
        num = np.zeros(out.shape)
        den = np.zeros(out.shape)
        for j in range(K):
            if j == k:
                continue
            bj, bk = b[..., j], b[..., k]
            bal = 1.0 - np.abs(bj - bk) / np.clip(bj + bk, 1e-12, None)
            num += bj * bal
            den += bj
        out += b[..., k] * (num / np.clip(den, 1e-12, None))
    return out


# ---- calibration metrics (multi-class) --------------------------------------

def brier_score(p: np.ndarray, y: np.ndarray) -> float:
    """Multi-class Brier: mean over samples of sum_k (p_k - 1[y=k])^2."""
    p = np.asarray(p, float)
    y = np.asarray(y, int)
    onehot = np.zeros_like(p)
    onehot[np.arange(len(y)), y] = 1.0
    return float(((p - onehot) ** 2).sum(axis=1).mean())


def nll(p: np.ndarray, y: np.ndarray) -> float:
    p = np.asarray(p, float)
    y = np.asarray(y, int)
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0)).mean())


def ece(p: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error using top-1 confidence."""
    p = np.asarray(p, float)
    y = np.asarray(y, int)
    if len(y) == 0:
        return float("nan")
    conf = p.max(axis=1)
    pred = p.argmax(axis=1)
    correct = (pred == y).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    e = 0.0
    n = len(y)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        m = (conf > lo) & (conf <= hi) if b > 0 else (conf >= lo) & (conf <= hi)
        if m.sum() == 0:
            continue
        e += (m.sum() / n) * abs(correct[m].mean() - conf[m].mean())
    return float(e)


def accuracy(p: np.ndarray, y: np.ndarray) -> float:
    return float((np.asarray(p).argmax(axis=1) == np.asarray(y, int)).mean())


def state_index(label: str) -> int:
    return STATES.index(label)


# ---- torch EDL loss (for the learned local scorer, Mode B) -------------------

def make_edl_loss(anneal_epochs: int = 10, kl_lambda: float = 0.5):
    """Bayes-risk cross-entropy under the Dirichlet + annealed KL to uniform on
    the *misleading* (wrong-class) evidence. Generalizes the Care-AI EviCARE
    binary EDL loss to K classes (Sensoy et al., 2018)."""
    import torch

    def kl_dirichlet_uniform(alpha):
        K = alpha.shape[1]
        S = alpha.sum(dim=1, keepdim=True)
        t1 = (torch.lgamma(S.squeeze(1)) - torch.lgamma(alpha).sum(dim=1)
              - torch.lgamma(torch.tensor(float(K), device=alpha.device)))
        t2 = ((alpha - 1.0) * (torch.digamma(alpha) - torch.digamma(S))).sum(dim=1)
        return t1 + t2

    def loss_fn(logits, y, epoch):
        evidence = torch.nn.functional.softplus(logits)
        alpha = evidence + 1.0
        S = alpha.sum(dim=1, keepdim=True)
        y1h = torch.zeros_like(alpha)
        y1h.scatter_(1, y.view(-1, 1), 1.0)
        bayes_ce = (y1h * (torch.digamma(S) - torch.digamma(alpha))).sum(dim=1)
        alpha_tilde = y1h + (1.0 - y1h) * alpha
        lam = min(1.0, float(epoch) / max(1, anneal_epochs)) * kl_lambda
        kl = kl_dirichlet_uniform(alpha_tilde)
        return (bayes_ce + lam * kl).mean()

    return loss_fn
