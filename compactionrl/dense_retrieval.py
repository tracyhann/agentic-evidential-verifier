"""Dense retriever (bge-small-en-v1.5), drop-in for GlobalBM25.

Two-stage IR upgrade: replace the lexical first stage (BM25) with a semantic embedder so
multi-hop / paraphrase evidence that shares no query words is still retrieved. Same interface
as GlobalBM25 (.docs, .topk) so the environment/engines are unchanged. Also exposes .embed for
belief-store retrieval (M1/M2), replacing the weak BM25-over-claims.

Corpus embeddings are cached to disk (data/corpus_emb.pt) so re-runs skip the ~minutes precompute.
"""
import os

import torch
from transformers import AutoModel, AutoTokenizer

MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class DenseEmbedder:
    def __init__(self, device="cuda"):
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.model = AutoModel.from_pretrained(MODEL, dtype=torch.float16).to(device).eval()
        self.device = device

    @torch.inference_mode()
    def embed(self, texts, is_query=False, bs=256):
        if is_query:
            texts = [QUERY_PREFIX + t for t in texts]
        out = []
        for i in range(0, len(texts), bs):
            chunk = texts[i:i + bs]
            enc = self.tok(chunk, padding=True, truncation=True, max_length=256,
                           return_tensors="pt").to(self.device)
            with torch.autocast("cuda", dtype=torch.float16):
                h = self.model(**enc).last_hidden_state[:, 0]     # bge: CLS pooling
            out.append(torch.nn.functional.normalize(h, dim=-1).float().cpu())
        return torch.cat(out)


class DenseSearcher:
    """Same interface as GlobalBM25: .docs (list of (title,text)) and .topk(query, exclude, k)."""

    def __init__(self, docs, embedder=None, device="cuda", cache="data/corpus_emb.pt"):
        self.docs = docs
        self.embedder = embedder or DenseEmbedder(device)
        self.device = device
        cache_path = os.path.join(ROOT, cache)
        if os.path.exists(cache_path):
            self.emb = torch.load(cache_path).to(device)
        else:
            texts = [f"{t}. {x}" for t, x in docs]
            print(f"[dense] embedding {len(texts)} corpus docs...", flush=True)
            self.emb = self.embedder.embed(texts).to(device)
            torch.save(self.emb.cpu(), cache_path)
            print("[dense] cached corpus embeddings", flush=True)

    def topk(self, query: str, exclude: set, k: int = 4):
        q = self.embedder.embed([query], is_query=True).to(self.device)   # [1,d]
        sims = (self.emb @ q.T).squeeze(1)                                # cosine (normalized)
        order = torch.argsort(sims, descending=True).tolist()
        return [i for i in order if i not in exclude][:k]

    # for belief-store retrieval (M1/M2): rank arbitrary claim texts against a query
    def rank_claims(self, query: str, claims, k: int):
        if not claims:
            return []
        ce = self.embedder.embed(claims).to(self.device)
        qe = self.embedder.embed([query], is_query=True).to(self.device)
        sims = (ce @ qe.T).squeeze(1)
        order = torch.argsort(sims, descending=True).tolist()
        return [claims[i] for i in order[:k]]
