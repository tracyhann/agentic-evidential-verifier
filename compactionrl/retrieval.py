"""Global BM25 retrieval over the union of all episode paragraph pools (~83k docs).

Search-R1-style corpus-restricted retrieval: gold paragraphs for every question are
in the corpus, but the second hop of a bridge question is not lexically reachable
from the question alone — multi-turn query reformulation is required.
"""

import json
import math
from collections import Counter, defaultdict

from .env import _tok


class GlobalBM25:
    def __init__(self, docs, k1: float = 1.5, b: float = 0.75,
                 max_query_terms: int = 8, candidate_df_cutoff: int = 4000):
        # docs: list of (title, text)
        self.docs = docs
        self.k1, self.b = k1, b
        self.max_query_terms = max_query_terms
        self.candidate_df_cutoff = candidate_df_cutoff
        self.tfs, self.doc_len, self.index = [], [], defaultdict(list)
        for i, (t, x) in enumerate(docs):
            toks = _tok(t + " " + x)
            tf = Counter(toks)
            self.tfs.append(tf)
            self.doc_len.append(len(toks))
            for w in tf:
                self.index[w].append(i)
        n = len(docs)
        self.avgdl = max(1.0, sum(self.doc_len) / max(1, n))
        self.idf = {w: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5))
                    for w, p in self.index.items()}

    def topk(self, query: str, exclude: set, k: int = 2):
        q = _tok(query)
        if not q:
            return []
        qterms = sorted(set(q), key=lambda w: -self.idf.get(w, 0.0))[: self.max_query_terms]
        cands = set()
        for w in qterms:
            posting = self.index.get(w, ())
            if 0 < len(posting) <= self.candidate_df_cutoff:
                cands.update(posting)
        if not cands:  # all terms too common: fall back to the rarest term's postings
            for w in qterms:
                cands.update(self.index.get(w, ())[:5000])
        scored = []
        for i in cands:
            if i in exclude:
                continue
            tf, dl = self.tfs[i], self.doc_len[i]
            s = 0.0
            for w in qterms:
                f = tf.get(w)
                if not f:
                    continue
                s += self.idf[w] * f * (self.k1 + 1) / (
                    f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            if s > 0:
                scored.append((s, i))
        scored.sort(key=lambda t: (-t[0], t[1]))
        return [i for _, i in scored[:k]]


def load_corpus(path):
    docs = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            docs.append((r["title"], r["text"]))
    return docs
