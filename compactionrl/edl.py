"""EDL gating heads (frozen, from SingleBicycle/aev-edl-heads).

DeBERTa-v3-base cross-encoders trained with the Sensoy et al. 2018 EDL loss.
alpha = softplus(logits) + 1; U = K / sum(alpha). Decision abstains (-> caller
quarantines) when U >= tau_eff, with the model card's validated conformal rule
tau_eff = max(served_tau, batch 85th-percentile of U).
"""

import json
from dataclasses import dataclass
from typing import List, Tuple

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

HEAD_DIR = "models/aev-edl-heads"
SERVED_TAU = {"admission": 0.13644114136695862, "merge": 0.2299533814191818, "relation": 0.150}
CONFORMAL_Q = 0.85


class _Head(nn.Module):
    def __init__(self, ckpt_dir: str):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(
            "microsoft/deberta-v3-base", dtype=torch.float32
        )
        sd = torch.load(f"{ckpt_dir}/model.pt", map_location="cpu", weights_only=True)
        k = sd["head"]["1.weight"].shape[0]
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(768, k))
        self.backbone.load_state_dict(sd["backbone"])
        self.head.load_state_dict(sd["head"])
        self.K = k
        self.meta = json.load(open(f"{ckpt_dir}/meta.json"))


class EDLCascade:
    """Batched admission / merge / relation gating with conformal thresholds."""

    def __init__(self, root: str = HEAD_DIR, device: str = "cuda", conformal: bool = True):
        self.tok = AutoTokenizer.from_pretrained("microsoft/deberta-v3-base", use_fast=False)
        self.adm = _Head(f"{root}/edl_head_admission").to(device).eval()
        self.mrg = _Head(f"{root}/edl_head_merge").to(device).eval()
        self.rel = _Head(f"{root}/edl_deberta").to(device).eval()
        self.device = device
        self.conformal = conformal
        for m in (self.adm, self.mrg, self.rel):
            for p in m.parameters():
                p.requires_grad_(False)

    def to(self, device):
        """Move all three heads and update the scoring device (keep them consistent).

        The cascade (~2.2GB fp32) is offloaded to CPU during the PPO update, whose
        policy+critic residency is calibrated to fill the GPU; leaving the heads
        resident caused a paged-optimizer illegal memory access."""
        self.device = device
        self.adm.to(device)
        self.mrg.to(device)
        self.rel.to(device)
        return self

    @torch.inference_mode()
    def _score(self, head: _Head, pairs: List[Tuple[str, str]], bs: int = 256):
        ps, us = [], []
        for i in range(0, len(pairs), bs):
            chunk = pairs[i: i + bs]
            enc = self.tok(
                [a for a, _ in chunk], [b for _, b in chunk],
                truncation=True, max_length=256, padding=True, return_tensors="pt",
            ).to(self.device)
            h = head.backbone(**enc).last_hidden_state[:, 0]
            ev = torch.nn.functional.softplus(head.head(h))
            alpha = ev + 1
            us.append(head.K / alpha.sum(-1))
            ps.append(alpha / alpha.sum(-1, keepdim=True))
        return torch.cat(ps).cpu(), torch.cat(us).cpu()

    def _tau(self, name: str, U: torch.Tensor) -> float:
        tau = SERVED_TAU[name]
        if self.conformal and len(U) >= 8:
            tau = max(tau, torch.quantile(U, CONFORMAL_Q).item())
        return tau

    def admission(self, pairs):
        """pairs: (question, claim). Returns (admit, uncertain, p_admit) per pair."""
        if not pairs:
            return []
        p, U = self._score(self.adm, pairs)
        tau = self._tau("admission", U)
        return [
            (bool(p[i, 0] > 0.5 and U[i] < tau), bool(U[i] >= tau), float(p[i, 0]))
            for i in range(len(pairs))
        ]

    def merge(self, pairs):
        """pairs: (claim, belief). Returns (merge: bool, uncertain: bool)."""
        if not pairs:
            return []
        p, U = self._score(self.mrg, pairs)
        tau = self._tau("merge", U)
        return [(bool(p[i, 0] > 0.5 and U[i] < tau), bool(U[i] >= tau)) for i in range(len(pairs))]

    def relation(self, pairs):
        """pairs: (claim, belief). Returns (label in {supports,contradicts,none}, uncertain)."""
        if not pairs:
            return []
        p, U = self._score(self.rel, pairs)
        tau = self._tau("relation", U)
        labels = ["supports", "contradicts", "none"]
        out = []
        for i in range(len(pairs)):
            out.append((labels[int(p[i].argmax())], bool(U[i] >= tau)))
        return out
