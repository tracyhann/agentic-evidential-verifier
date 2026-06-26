"""Phase-2 / 02 - Learned local EDL scorer (trained by us on FEVER).

Replaces the off-the-shelf NLI model with a small EDL head we train ourselves on
FEVER gold-evidence (real per-evidence support/refute/NEI labels), on top of the
same frozen bge-small encoder. Pair features = [h_claim, h_ev, h_c*h_e,
|h_c-h_e|] -> MLP -> softplus evidence -> Dirichlet, trained with the EDL
Bayes-risk loss. We then build a `learned` evidence cache for all graph nodes and
re-run the inflation experiment to show the correction holds with OUR scorer,
not just NLI.
"""
from __future__ import annotations

import json
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import STATE_INDEX
from .schema import content_hash, read_jsonl
from .utils import ART, EMB, GRAPHS, device, get_logger

LOG = get_logger("p2_02_learned_local")

LABEL3 = {"SUPPORTS": 0, "REFUTES": 1, "NOT ENOUGH INFO": 2}   # -> support, refute, insufficient
STATE_OF_3 = [STATE_INDEX["support"], STATE_INDEX["refute"], STATE_INDEX["insufficient"]]
MODELS = ART / "models"
MODELS.mkdir(exist_ok=True)


# ---- FEVER loading ----------------------------------------------------------

def load_fever(split: str, max_n: Optional[int] = None) -> Tuple[List[str], List[str], List[int]]:
    from datasets import load_dataset
    ds = load_dataset("copenlu/fever_gold_evidence", split=split, streaming=True)
    claims, evs, ys = [], [], []
    for i, r in enumerate(ds):
        lab = r.get("label")
        if lab not in LABEL3:
            continue
        ev = r.get("evidence") or []
        sents = []
        for e in ev:
            # e is [page, sent_id, sentence_text] (text may be at index 2)
            if isinstance(e, (list, tuple)) and len(e) >= 3 and isinstance(e[2], str):
                sents.append(e[2])
            elif isinstance(e, str):
                sents.append(e)
        ev_text = " ".join(sents[:3]).strip()
        if not ev_text:
            continue
        claims.append(r["claim"].strip()); evs.append(ev_text); ys.append(LABEL3[lab])
        if max_n and len(claims) >= max_n:
            break
    return claims, evs, ys


def pair_feat(hc: np.ndarray, he: np.ndarray) -> np.ndarray:
    """[h_claim, h_ev, h_c*h_e, |h_c-h_e|]."""
    return np.concatenate([hc, he, hc * he, np.abs(hc - he)], axis=-1)


# ---- EDL head ---------------------------------------------------------------

def _make_head(in_dim: int):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(in_dim, 256), nn.ReLU(), nn.Dropout(0.1),
                         nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 3))


def train_fever_edl(max_train: int = 60000, max_val: int = 8000, epochs: int = 12) -> Dict:
    import torch
    from .edl import make_edl_loss
    from .projector import STEncoder
    dev = device()
    LOG.info("loading FEVER (train<=%d, val<=%d)...", max_train, max_val)
    ctr, etr, ytr = load_fever("train", max_train)
    cva, eva, yva = load_fever("validation", max_val)
    enc = STEncoder()
    LOG.info("embedding %d train + %d val pairs on %s", len(ctr), len(cva), dev)
    Xtr = pair_feat(enc.encode(ctr), enc.encode(etr)).astype(np.float32)
    Xva = pair_feat(enc.encode(cva), enc.encode(eva)).astype(np.float32)
    ytr = np.array(ytr); yva = np.array(yva)

    head = _make_head(Xtr.shape[1]).to(dev)
    opt = torch.optim.Adam(head.parameters(), lr=1e-3, weight_decay=1e-5)
    edl_loss = make_edl_loss(anneal_epochs=epochs, kl_lambda=0.3)
    Xt = torch.tensor(Xtr, device=dev); yt = torch.tensor(ytr, device=dev)
    bs = 512
    for ep in range(epochs):
        head.train(); perm = torch.randperm(len(Xt), device=dev)
        for i in range(0, len(Xt), bs):
            idx = perm[i:i + bs]
            logits = head(Xt[idx])
            loss = edl_loss(logits, yt[idx], ep)
            opt.zero_grad(); loss.backward(); opt.step()
    # eval
    head.eval()
    with torch.no_grad():
        vlog = head(torch.tensor(Xva, device=dev)).cpu().numpy()
    pred = vlog.argmax(1)
    from sklearn.metrics import f1_score
    macro = f1_score(yva, pred, average="macro")
    maj = max(np.bincount(yva)) / len(yva)
    acc = (pred == yva).mean()
    LOG.info("FEVER val: macro-F1=%.3f acc=%.3f (majority acc=%.3f)", macro, acc, maj)
    # save head
    torch.save(head.state_dict(), MODELS / "fever_edl_head.pt")
    meta = {"in_dim": int(Xtr.shape[1]), "val_macro_f1": float(macro), "val_acc": float(acc),
            "majority_acc": float(maj), "n_train": len(ctr), "n_val": len(cva)}
    (MODELS / "fever_edl_head.json").write_text(json.dumps(meta, indent=2))
    return meta


# ---- build `learned` evidence cache over graph nodes -------------------------

NLI_SCALE = 6.0  # match the NLI scorer's evidence magnitude for comparability


def _evidence_from_head_logits(logits: np.ndarray) -> np.ndarray:
    """3-logit -> 4-state evidence vector (conflict left to fusion)."""
    e3 = np.log1p(np.exp(-np.abs(logits))) + np.maximum(logits, 0.0)  # softplus
    out = np.zeros(4)
    for j, s in enumerate(STATE_OF_3):
        out[s] = e3[j]
    return out


def build_learned_cache(graph_files: List[str], out_name: str = "learned_evidence.npz") -> None:
    import torch
    from .projector import emb, load_cache
    load_cache()
    meta = json.loads((MODELS / "fever_edl_head.json").read_text())
    head = _make_head(meta["in_dim"]).to(device())
    head.load_state_dict(torch.load(MODELS / "fever_edl_head.pt", map_location=device()))
    head.eval()

    pairs: Dict[str, Tuple[str, str]] = {}
    for gf in graph_files:
        from pathlib import Path
        if not Path(gf).exists():
            continue
        for d in read_jsonl(gf):
            g = d["graph"] if "graph" in d else d
            claim = g["target"]["content"]
            for n in g["evidence_nodes"]:
                pairs[content_hash(n["content"]) + "_" + content_hash(claim)] = (n["content"], claim)
    keys = list(pairs)
    LOG.info("scoring %d unique (evidence, claim) pairs with learned head", len(keys))
    feats = np.stack([pair_feat(emb(pairs[k][1]), emb(pairs[k][0])) for k in keys]).astype(np.float32)
    with torch.no_grad():
        logits = head(torch.tensor(feats, device=device())).cpu().numpy()
    E = np.stack([_evidence_from_head_logits(logits[i]) for i in range(len(keys))]).astype(np.float32)
    # scale so a confident node ~ NLI magnitude
    mx = E.max(axis=1, keepdims=True); mx[mx < 1e-6] = 1.0
    E = NLI_SCALE * E / np.maximum(mx, E.max())  # normalize peak to ~NLI_SCALE band
    np.savez_compressed(EMB / out_name, keys=np.array(keys), evidence=E.astype(np.float32))
    LOG.info("cached %d learned-evidence pairs -> %s", len(keys), out_name)


_LEARNED_CACHE: Optional[Dict[str, np.ndarray]] = None


def learned_evidence(node, target) -> np.ndarray:
    global _LEARNED_CACHE
    if _LEARNED_CACHE is None:
        z = np.load(EMB / "learned_evidence.npz", allow_pickle=True)
        _LEARNED_CACHE = {str(k): z["evidence"][i] for i, k in enumerate(z["keys"])}
    k = content_hash(node.content) + "_" + content_hash(target.content)
    return _LEARNED_CACHE[k].astype(float) if k in _LEARNED_CACHE else np.full(4, 0.1)


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-train", type=int, default=60000)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--cache", action="store_true", help="also build the learned-evidence cache")
    args = ap.parse_args()
    train_fever_edl(max_train=args.max_train, epochs=args.epochs)
    if args.cache:
        files = [str(GRAPHS / f"stress_graphs.{sp}.jsonl") for sp in ("dev", "test")]
        files += [str(GRAPHS / f"trace_prefixes.{sp}.jsonl") for sp in ("dev", "test")]
        build_learned_cache(files)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
