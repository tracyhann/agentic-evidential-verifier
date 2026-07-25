"""Belief state for the EDL-gated agent.

The agent's internal state is a capped list of admitted atomic claims with
evidence masses and support/conflict tags, plus a quarantine buffer for
low-evidence claims. Raw observations never enter the acting context: they are
atomized, gated by the EDL cascade, and discarded.
"""

import re
from dataclasses import dataclass, field
from typing import List, Optional

MAX_BELIEFS = 12
MAX_QUARANTINE = 16
MAX_CLAIM_WORDS = 40
BELIEF_BUDGET_WORDS = 380      # soft-mode default total-state bound (~500 tokens)

_sent_re = re.compile(r"(?<=[.!?])\s+")


_clause_re = re.compile(r",\s+|;\s+|\s+[-—]\s+|\s+which\s+|\s+where\s+")


def atomize_v2(obs_text: str, max_words: int = 30) -> List[str]:
    """Clause-split long sentences into self-contained, title-prefixed sub-claims instead of
    hard-truncating at a word cap (which buries/cuts answer clauses). The title prefix keeps
    each fragment grounded, e.g. "[Goats Head Soup] released in August 1973"."""
    m = re.search(r"<information>(.*?)</information>", obs_text, re.DOTALL)
    if not m:
        return []
    claims = []
    for doc in m.group(1).split("\n\n"):
        doc = doc.strip(); title = ""
        tm = re.match(r"Title:\s*(.+)", doc); body = doc
        if tm:
            title = tm.group(1).strip(); body = doc[tm.end():].strip()
        for sent in _sent_re.split(body):
            sent = sent.strip()
            if len(sent.split()) < 4:
                continue
            if len(sent.split()) > max_words:
                parts = [p.strip() for p in _clause_re.split(sent) if len(p.split()) >= 4]
                for p in (parts or [" ".join(sent.split()[:max_words])]):
                    claims.append(f"[{title}] {p}" if title else p)
            else:
                claims.append(f"[{title}] {sent}" if title else sent)
        if not body and title:
            claims.append(f"[{title}]")
    return claims[:24]


def atomize(obs_text: str) -> List[str]:
    """Rule-based atomizer: title-prefixed sentence split of <information> blocks."""
    m = re.search(r"<information>(.*?)</information>", obs_text, re.DOTALL)
    if not m:
        return []
    claims = []
    for doc in m.group(1).split("\n\n"):
        doc = doc.strip()
        title = ""
        tm = re.match(r"Title:\s*(.+)", doc)
        body = doc
        if tm:
            title = tm.group(1).strip()
            body = doc[tm.end():].strip()
        for sent in _sent_re.split(body):
            sent = sent.strip()
            if len(sent.split()) < 4:
                continue
            sent = " ".join(sent.split()[:MAX_CLAIM_WORDS])
            claims.append(f"[{title}] {sent}" if title else sent)
        if not body and title:
            claims.append(f"[{title}]")
    return claims[:24]


def atomize_soft(obs_text: str) -> List[str]:
    """Non-truncating atomizer: whole title-prefixed sentences at their NATURAL (dynamic) length.
    Per-claim length is unbounded here on purpose -- the belief state bounds TOTAL size via a token
    budget with value-per-token eviction (soft mode), so a claim stays as long as it needs to be to
    remain self-contained rather than being chopped at an arbitrary word cap."""
    m = re.search(r"<information>(.*?)</information>", obs_text, re.DOTALL)
    if not m:
        return []
    claims = []
    for doc in m.group(1).split("\n\n"):
        doc = doc.strip(); title = ""
        tm = re.match(r"Title:\s*(.+)", doc); body = doc
        if tm:
            title = tm.group(1).strip(); body = doc[tm.end():].strip()
        for sent in _sent_re.split(body):
            sent = sent.strip()
            if len(sent.split()) < 4:
                continue
            claims.append(f"[{title}] {sent}" if title else sent)  # NO truncation
        if not body and title:
            claims.append(f"[{title}]")
    return claims[:24]


def get_atomizer(cfg):
    """Select the atomizer from cfg. belief_soft -> non-truncating; else v2=clause-split, v1=word-cap."""
    if getattr(cfg, "belief_soft", False):
        return atomize_soft
    return atomize_v2 if getattr(cfg, "atomizer", "v1") == "v2" else atomize


@dataclass
class Belief:
    text: str
    mass: int = 1
    turn: int = 0
    supports: List[int] = field(default_factory=list)
    conflicts: List[int] = field(default_factory=list)


class BeliefState:
    def __init__(self, soft: bool = False, budget_words: int = BELIEF_BUDGET_WORDS):
        self.soft = soft                 # dynamic total-budget mode (vs fixed 12-count)
        self.budget_words = budget_words
        self.beliefs: List[Belief] = []
        self.quarantine: List[str] = []
        self.n_admitted = 0
        self.n_ignored = 0
        self.n_merged = 0
        self.n_quarantined = 0
        self.n_promoted = 0
        self.n_conflicts = 0

    # ------------------------------------------------------------ update
    def update(self, claims: List[str], cascade, question: str, turn: int):
        """Run the gated cascade for a batch of atomized claims."""
        if not claims:
            return
        adm = cascade.admission([(question, c) for c in claims])
        admitted = []
        for c, (ok, unc, p_admit) in zip(claims, adm):
            if ok:
                admitted.append(c)
            elif unc and p_admit > 0.5 and len(self.quarantine) < MAX_QUARANTINE:
                # low-evidence but plausible: hold out of acting context, recoverable
                self.quarantine.append(c)
                self.n_quarantined += 1
            else:
                self.n_ignored += 1

        for claim in admitted:
            # promotion check: does this claim corroborate a quarantined one?
            if self.quarantine:
                qm = cascade.merge([(claim, q) for q in self.quarantine])
                hit = next((j for j, (mg, _) in enumerate(qm) if mg), None)
                if hit is not None:
                    promoted = self.quarantine.pop(hit)
                    self._append(Belief(promoted, mass=2, turn=turn))
                    self.n_promoted += 1
            if self.beliefs:
                mm = cascade.merge([(claim, b.text) for b in self.beliefs])
                hit = next((j for j, (mg, _) in enumerate(mm) if mg), None)
                if hit is not None:
                    self.beliefs[hit].mass += 1
                    self.n_merged += 1
                    continue
                rels = cascade.relation([(claim, b.text) for b in self.beliefs])
                rel_support = [j for j, (lab, unc) in enumerate(rels) if lab == "supports" and not unc]
                rel_conflict = [j for j, (lab, unc) in enumerate(rels) if lab == "contradicts" and not unc]
                all_none_uncertain = all(lab == "none" and unc for lab, unc in rels)
                if all_none_uncertain and len(self.quarantine) < MAX_QUARANTINE:
                    self.quarantine.append(claim)
                    self.n_quarantined += 1
                    continue
                b = Belief(claim, turn=turn, supports=rel_support, conflicts=rel_conflict)
                self.n_conflicts += len(rel_conflict)
                for j in rel_conflict:
                    self.beliefs[j].conflicts.append(len(self.beliefs))
                self._append(b)
            else:
                self._append(Belief(claim, turn=turn))
            self.n_admitted += 1

    def _words(self) -> int:
        return sum(len(b.text.split()) for b in self.beliefs)

    def _append(self, b: Belief):
        self.beliefs.append(b)
        if self.soft:
            # dynamic bound: evict lowest value-per-word until total size fits the budget
            while self._words() > self.budget_words and len(self.beliefs) > 1:
                self.evict_one()
        elif len(self.beliefs) > MAX_BELIEFS:
            self.evict_one()

    def evict_one(self) -> bool:
        """Evict the lowest-value belief. Fixed mode: (mass, recency; conflict-tagged last).
        Soft mode: lowest VALUE-PER-WORD (corroboration+recency divided by length), so a long
        low-value claim is dropped before a short high-value one -- length matters continuously
        instead of via a hard per-claim cap. Also called by the rollout engine until the serialized
        state fits the window budget."""
        if len(self.beliefs) <= 1:
            return False
        if self.soft:
            def key(i):
                b = self.beliefs[i]
                val = b.mass * 5 + b.turn                 # corroboration (heavy) + recency
                return (bool(b.conflicts), val / max(1, len(b.text.split())))
            idx = min(range(len(self.beliefs)), key=key)
        else:
            idx = min(
                range(len(self.beliefs)),
                key=lambda i: (bool(self.beliefs[i].conflicts), self.beliefs[i].mass, self.beliefs[i].turn),
            )
        self.beliefs.pop(idx)
        for bb in self.beliefs:
            bb.supports = [j if j < idx else j - 1 for j in bb.supports if j != idx]
            bb.conflicts = [j if j < idx else j - 1 for j in bb.conflicts if j != idx]
        return True

    # ------------------------------------------------------------ serialize
    def serialize(self) -> str:
        if not self.beliefs:
            return "(no verified beliefs yet — search to gather evidence)"
        lines = []
        for i, b in enumerate(self.beliefs):
            tags = []
            if b.mass > 1:
                tags.append(f"x{b.mass} corroborated")
            if b.conflicts:
                tags.append("CONFLICTS with #" + ",".join(str(j + 1) for j in b.conflicts))
            suffix = f"  ({'; '.join(tags)})" if tags else ""
            lines.append(f"{i + 1}. {b.text}{suffix}")
        if self.quarantine:
            lines.append(f"[{len(self.quarantine)} low-evidence claim(s) held in quarantine]")
        return "\n".join(lines)

    def stats(self):
        return {
            "n_beliefs": len(self.beliefs),
            "admitted": self.n_admitted,
            "ignored": self.n_ignored,
            "merged": self.n_merged,
            "quarantined": self.n_quarantined,
            "promoted": self.n_promoted,
            "conflicts": self.n_conflicts,
        }
