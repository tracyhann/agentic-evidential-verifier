"""Component 03 - Projector / encoder.

Frozen text encoder over target/evidence text (GPU sentence-transformer when
available, deterministic TF-IDF fallback otherwise) plus light pair features.
Only `content` text and *safe* provenance flags are exposed -- dataset identity,
split, and perturbation family never enter the feature path.

Embeddings are cached by content hash so the rest of the pipeline is fast and
deterministic.
"""
from __future__ import annotations

import json
from typing import Dict, List, Optional

import numpy as np

from .schema import EvidenceNode, content_hash, read_jsonl
from .utils import EMB, GRAPHS, device, get_logger

LOG = get_logger("03_projector")

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
_CACHE: Optional[Dict[str, np.ndarray]] = None
_ENCODER_NAME: Optional[str] = None


# ---- encoder backends --------------------------------------------------------

class STEncoder:
    def __init__(self, name: str = DEFAULT_MODEL):
        from sentence_transformers import SentenceTransformer
        self.name = name
        self.model = SentenceTransformer(name, device=device())

    def encode(self, texts: List[str]) -> np.ndarray:
        v = self.model.encode(texts, batch_size=256, normalize_embeddings=True,
                              show_progress_bar=False, convert_to_numpy=True)
        return v.astype(np.float32)


class TfidfEncoder:
    """Deterministic fallback: char+word TF-IDF fit on the corpus, L2-normalized."""
    def __init__(self, corpus: List[str], dim: int = 384):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.name = "tfidf+svd"
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=40000)
        X = self.vec.fit_transform(corpus)
        d = min(dim, X.shape[1] - 1)
        self.svd = TruncatedSVD(n_components=d, random_state=0)
        self.svd.fit(X)

    def encode(self, texts: List[str]) -> np.ndarray:
        X = self.vec.transform(texts)
        Z = self.svd.transform(X).astype(np.float32)
        n = np.linalg.norm(Z, axis=1, keepdims=True)
        return Z / np.clip(n, 1e-8, None)


def get_encoder(corpus: Optional[List[str]] = None, prefer: str = "auto"):
    if prefer in ("auto", "st"):
        try:
            enc = STEncoder(DEFAULT_MODEL)
            LOG.info("using sentence-transformer encoder %s on %s", enc.name, device())
            return enc
        except Exception as e:
            LOG.warning("sentence-transformer unavailable (%s); falling back to TF-IDF", type(e).__name__)
    enc = TfidfEncoder(corpus or ["a b", "c d"])
    LOG.info("using %s encoder", enc.name)
    return enc


# ---- cache build / load ------------------------------------------------------

def _collect_texts() -> List[str]:
    texts = set()
    for sp in ("train", "dev", "test"):
        p = GRAPHS / f"stress_graphs.{sp}.jsonl"
        if not p.exists():
            continue
        for d in read_jsonl(str(p)):
            g = d["graph"]
            texts.add(g["target"]["content"])
            for n in g["evidence_nodes"]:
                texts.add(n["content"])
    return sorted(texts)


def build_cache(prefer: str = "auto") -> None:
    texts = _collect_texts()
    LOG.info("embedding %d unique texts", len(texts))
    enc = get_encoder(texts, prefer=prefer)
    mat = enc.encode(texts)
    hashes = [content_hash(t) for t in texts]
    # dedup by hash (hash collisions on identical normalized text are intended)
    seen = {}
    rows, keep_idx = [], []
    for i, h in enumerate(hashes):
        if h not in seen:
            seen[h] = len(rows)
            rows.append(h)
            keep_idx.append(i)
    M = mat[keep_idx]
    np.savez_compressed(EMB / "text_emb.npz", matrix=M, hashes=np.array(rows))
    (EMB / "encoder.json").write_text(json.dumps({"encoder": enc.name, "dim": int(M.shape[1]),
                                                  "n": int(M.shape[0])}, indent=2))
    LOG.info("cached %d embeddings dim=%d encoder=%s", M.shape[0], M.shape[1], enc.name)


def load_cache() -> Dict[str, np.ndarray]:
    global _CACHE, _ENCODER_NAME
    if _CACHE is not None:
        return _CACHE
    z = np.load(EMB / "text_emb.npz", allow_pickle=True)
    M, H = z["matrix"], z["hashes"]
    _CACHE = {str(h): M[i] for i, h in enumerate(H)}
    try:
        _ENCODER_NAME = json.loads((EMB / "encoder.json").read_text())["encoder"]
    except Exception:
        _ENCODER_NAME = "unknown"
    return _CACHE


def emb(text: str) -> np.ndarray:
    c = load_cache()
    h = content_hash(text)
    if h in c:
        return c[h]
    # unseen text (shouldn't happen after build_cache): zero vector
    any_v = next(iter(c.values()))
    return np.zeros_like(any_v)


def encoder_name() -> str:
    load_cache()
    return _ENCODER_NAME or "unknown"


# ---- similarity / pair features ---------------------------------------------

def cosine(a: str, b: str) -> float:
    va, vb = emb(a), emb(b)
    return float(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-9))


def lexical_jaccard(a: str, b: str) -> float:
    ta, tb = set(a.lower().split()), set(b.lower().split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def pair_features(ni: EvidenceNode, nj: EvidenceNode) -> Dict[str, float]:
    """Safe (leakage-free) pair features for the learned dependency estimator
    and the semantic-only baseline. No perturbation family, no dataset id."""
    cos = cosine(ni.content, nj.content)
    jac = lexical_jaccard(ni.content, nj.content)
    same_src = 1.0 if (ni.source_id and ni.source_id == nj.source_id) else 0.0
    same_doc = 1.0 if (ni.document_id and ni.document_id == nj.document_id) else 0.0
    parent_link = 1.0 if (ni.node_id in nj.parent_ids or nj.node_id in ni.parent_ids) else 0.0
    type_match = 1.0 if ni.node_type == nj.node_type else 0.0
    st_i, st_j = ni.stance_label or "mentions", nj.stance_label or "mentions"
    stance_same = 1.0 if st_i == st_j else 0.0
    opp = {("supports", "refutes"), ("refutes", "supports")}
    stance_opp = 1.0 if (st_i, st_j) in opp else 0.0
    return {"cos": cos, "jac": jac, "same_src": same_src, "same_doc": same_doc,
            "parent_link": parent_link, "type_match": type_match,
            "stance_same": stance_same, "stance_opp": stance_opp}


PAIR_FEATURE_ORDER = ["cos", "jac", "same_src", "same_doc", "parent_link",
                      "type_match", "stance_same", "stance_opp"]


def pair_feature_vec(ni: EvidenceNode, nj: EvidenceNode) -> np.ndarray:
    f = pair_features(ni, nj)
    return np.array([f[k] for k in PAIR_FEATURE_ORDER], dtype=np.float32)


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="auto", choices=["auto", "st", "tfidf"])
    args = ap.parse_args()
    build_cache(prefer=args.encoder)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
