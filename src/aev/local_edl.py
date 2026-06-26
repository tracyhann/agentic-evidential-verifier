"""Component 04 - Local evidential scorer.

Produces a per-node non-negative evidence vector over (support, refute,
insufficient, conflict).  Two modes:

  Mode A (gold):  evidence derived from the node's gold stance label.  Isolates
                  the fusion mechanism from scorer noise (plan 11.5 Step-1 A).
  Mode B (nli):   a learned local scorer = a pretrained NLI model
                  (DeBERTa-v3 MNLI+FEVER+ANLI) reading (evidence, claim) text.
                  entailment->support, contradiction->refute, neutral->insufficient;
                  local conflict = 2*min(entail,contra).  Tests whether the
                  correction still helps with realistic learned local evidence.

Both return evidence the SAME way so fusion is identical across modes.
"""
from __future__ import annotations

import json
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import STATE_INDEX
from .schema import EvidenceNode, Target, content_hash, read_jsonl
from .utils import EMB, GRAPHS, device, get_logger

LOG = get_logger("04_local_edl")

GOLD_STRENGTH = 4.0       # evidence mass a confident node contributes on its dim
GOLD_LEAK = 0.10
NLI_SCALE = 6.0
NLI_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"

STANCE_TO_STATE = {
    "supports": "support", "refutes": "refute",
    "insufficient_for": "insufficient", "mentions": "insufficient",
    "conflicting": "conflict",
}


# ---- Mode A: gold-derived ----------------------------------------------------

def gold_evidence(node: EvidenceNode) -> np.ndarray:
    e = np.full(4, GOLD_LEAK, dtype=float)
    st = STANCE_TO_STATE.get(node.stance_label or "mentions", "insufficient")
    e[STATE_INDEX[st]] += GOLD_STRENGTH
    return e


# ---- Mode B: learned NLI scorer ----------------------------------------------

class NLIScorer:
    def __init__(self, name: str = NLI_MODEL):
        import torch
        from transformers import (AutoModelForSequenceClassification,
                                   AutoTokenizer)
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name).to(device()).eval()
        self.torch = torch
        # robust label mapping
        id2label = {int(k): v.lower() for k, v in self.model.config.id2label.items()}
        self.idx = {"entailment": None, "neutral": None, "contradiction": None}
        for i, lab in id2label.items():
            for key in self.idx:
                if key in lab:
                    self.idx[key] = i
        assert None not in self.idx.values(), f"bad id2label {id2label}"

    def score(self, premises: List[str], hypotheses: List[str], bs: int = 128) -> np.ndarray:
        import torch
        out = []
        for i in range(0, len(premises), bs):
            enc = self.tok(premises[i:i + bs], hypotheses[i:i + bs], truncation=True,
                           max_length=256, padding=True, return_tensors="pt").to(device())
            with torch.no_grad():
                logits = self.model(**enc).logits
            p = torch.softmax(logits, dim=-1).cpu().numpy()
            out.append(p)
        P = np.concatenate(out, axis=0)
        # reorder columns to [entail, neutral, contra]
        return P[:, [self.idx["entailment"], self.idx["neutral"], self.idx["contradiction"]]]


def nli_to_evidence(p_enc: np.ndarray) -> np.ndarray:
    """p_enc: (entail, neutral, contra) -> evidence (support, refute, insufficient, conflict)."""
    entail, neutral, contra = p_enc
    e = np.zeros(4)
    e[STATE_INDEX["support"]] = NLI_SCALE * entail
    e[STATE_INDEX["refute"]] = NLI_SCALE * contra
    e[STATE_INDEX["insufficient"]] = NLI_SCALE * neutral
    e[STATE_INDEX["conflict"]] = NLI_SCALE * 2.0 * min(entail, contra)
    return e


def _pair_key(ev_text: str, claim_text: str) -> str:
    return content_hash(ev_text) + "_" + content_hash(claim_text)


def build_nli_cache() -> None:
    """Compute NLI evidence for every unique (evidence, claim) pair, cache by hash."""
    pairs: Dict[str, Tuple[str, str]] = {}
    for sp in ("train", "dev", "test"):
        p = GRAPHS / f"stress_graphs.{sp}.jsonl"
        if not p.exists():
            continue
        for d in read_jsonl(str(p)):
            g = d["graph"]
            claim = g["target"]["content"]
            for n in g["evidence_nodes"]:
                pairs[_pair_key(n["content"], claim)] = (n["content"], claim)
    keys = list(pairs)
    LOG.info("scoring %d unique (evidence, claim) NLI pairs on %s", len(keys), device())
    scorer = NLIScorer()
    prem = [pairs[k][0] for k in keys]
    hyp = [pairs[k][1] for k in keys]
    P = scorer.score(prem, hyp)
    E = np.stack([nli_to_evidence(P[i]) for i in range(len(keys))]).astype(np.float32)
    np.savez_compressed(EMB / "nli_evidence.npz", keys=np.array(keys), evidence=E)
    (EMB / "nli.json").write_text(json.dumps({"model": NLI_MODEL, "n_pairs": len(keys)}, indent=2))
    LOG.info("cached NLI evidence for %d pairs (model=%s)", len(keys), NLI_MODEL)


_NLI_CACHE: Optional[Dict[str, np.ndarray]] = None


def _load_nli_cache() -> Dict[str, np.ndarray]:
    global _NLI_CACHE
    if _NLI_CACHE is None:
        _NLI_CACHE = {}
        for fn in ("nli_evidence.npz", "nli_evidence_traces.npz"):
            p = EMB / fn
            if p.exists():
                z = np.load(p, allow_pickle=True)
                K, E = z["keys"], z["evidence"]
                for i, k in enumerate(K):
                    _NLI_CACHE[str(k)] = E[i]
    return _NLI_CACHE


def build_nli_cache_from(graph_files: List[str], out_name: str) -> None:
    """Compute + cache NLI evidence for (evidence, claim) pairs found in the given
    graph jsonl files (used for phase-2 trace graphs whose texts aren't in the
    main cache)."""
    pairs: Dict[str, Tuple[str, str]] = {}
    for gf in graph_files:
        from pathlib import Path
        if not Path(gf).exists():
            continue
        for d in read_jsonl(gf):
            g = d["graph"] if "graph" in d else d
            claim = g["target"]["content"]
            for n in g["evidence_nodes"]:
                pairs[_pair_key(n["content"], claim)] = (n["content"], claim)
    keys = list(pairs)
    LOG.info("scoring %d unique trace (evidence, claim) NLI pairs on %s", len(keys), device())
    scorer = NLIScorer()
    P = scorer.score([pairs[k][0] for k in keys], [pairs[k][1] for k in keys])
    E = np.stack([nli_to_evidence(P[i]) for i in range(len(keys))]).astype(np.float32)
    np.savez_compressed(EMB / out_name, keys=np.array(keys), evidence=E)
    LOG.info("cached %d NLI pairs -> %s", len(keys), out_name)


def nli_evidence(node: EvidenceNode, target: Target) -> np.ndarray:
    c = _load_nli_cache()
    k = _pair_key(node.content, target.content)
    if k in c:
        return c[k].astype(float)
    return np.full(4, 0.1)  # unseen


# ---- unified accessor --------------------------------------------------------

def local_evidence(node: EvidenceNode, target: Target, mode: str = "gold") -> np.ndarray:
    if mode == "gold":
        return gold_evidence(node)
    if mode == "nli":
        return nli_evidence(node, target)
    if mode == "learned":
        from .local_edl_learned import learned_evidence
        return learned_evidence(node, target)
    raise ValueError(mode)


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="nli", choices=["nli", "gold", "traces"])
    args = ap.parse_args()
    if args.mode == "nli":
        build_nli_cache()
    elif args.mode == "traces":
        from .utils import GRAPHS
        build_nli_cache_from([str(GRAPHS / f"trace_prefixes.{sp}.jsonl")
                              for sp in ("dev", "test")], "nli_evidence_traces.npz")
    else:
        LOG.info("gold mode needs no precompute")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
