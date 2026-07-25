"""Idea 1+2: external-memory session agent with query-conditioned retrieval.

Contrast with the bounded belief list (session_belief) and the running summary (compaction):
- **Unbounded external store**: every atomized claim is kept (no eviction, no write-gate) --
  storage is cheap, so admit liberally; precision comes at READ time.
- **Query-conditioned retrieval**: each turn, retrieve the top-k claims relevant to the CURRENT
  question (BM25 over the store) into the acting context. The acting window stays bounded (<=C)
  regardless of store size -> fixes the eviction/interference failures of the bounded list.
- **mem_mode='m2'**: rank retrieval by BM25 x EDL-confidence (p_admit). Uncertainty is used as a
  soft SALIENCE signal at read time, NOT as a hard write-gate (the rescued evidential idea).

Everything is inference-time and reuses the same backbone; testable on the existing checkpoints.
"""
from typing import List

import torch

from .belief import atomize
from .env import SearchEnv, BM25Pool
from .prompts import SYSTEM_PROMPT_BELIEF
from .rollout import RolloutEngine, Window
from .session_rollout import QRec

RETRIEVE_K = 8


class _MEp:
    def __init__(self, sid, questions, searcher, cfg):
        self.sid = sid
        self.questions = questions
        self.searcher = searcher
        self.cfg = cfg
        self.qi = 0
        self.store: List[str] = []          # unbounded claim store
        self.conf: List[float] = []         # per-claim EDL admit-confidence (m2)
        self.last_action_text = ""
        self.q_turns = 0
        self.records: List[QRec] = []
        self.done = False
        self.env = SearchEnv(questions[0], searcher,
                             word_floor=cfg.obs_word_floor, max_docs=cfg.obs_max_docs)


class SessionMemoryEngine(RolloutEngine):
    def __init__(self, model, tokenizer, cfg, searcher, cascade, device="cuda",
                 max_turns_per_q=6, mem_mode="m1", oracle=False):
        super().__init__(model, tokenizer, cfg, searcher, device=device)
        self.cascade = cascade
        self.max_turns_per_q = max_turns_per_q
        self.mem_mode = mem_mode        # 'm1' = BM25 retrieval; 'm2' = BM25 x confidence
        self.oracle = oracle
        nothink = "\n/no_think" if getattr(cfg, "no_think", False) else ""
        self.sys_ids_belief = self._msg("system", SYSTEM_PROMPT_BELIEF + nothink)

    def _retrieve(self, ep, question, k=RETRIEVE_K):
        if not ep.store:
            return []
        # dense store retrieval when the corpus searcher is dense (fixes weak-BM25-over-claims)
        if hasattr(self.searcher, "embedder"):
            import torch
            ce = self.searcher.embedder.embed(ep.store).to(self.searcher.device)
            qe = self.searcher.embedder.embed([question], is_query=True).to(self.searcher.device)
            sims = (ce @ qe.T).squeeze(1).cpu()
            if self.mem_mode == "m2":
                sims = sims * torch.tensor(ep.conf)
            order = torch.argsort(sims, descending=True).tolist()
            return [ep.store[i] for i in order[:k] if sims[i] > 0.3]   # cosine floor
        pool = BM25Pool([("", c) for c in ep.store])
        order = sorted(range(len(ep.store)),
                       key=lambda i: -(pool.score(question, i) * (ep.conf[i] if self.mem_mode == "m2" else 1.0)))
        hits = [i for i in order if pool.score(question, i) > 0][:k]
        return [ep.store[i] for i in hits]

    def _acting_window(self, ep):
        w = Window()
        w.append(self.sys_ids_belief, False)
        q = ep.questions[ep.qi]["question"]
        retrieved = self._retrieve(ep, q)
        facts = ("\n".join(f"{i+1}. {c}" for i, c in enumerate(retrieved))
                 if retrieved else "(no relevant facts retrieved yet -- search)")
        user = (
            f"Question {ep.qi + 1}: {q}\n\n"
            f"Relevant facts retrieved from memory:\n{facts}\n\n"
            + (f"{ep.last_action_text}\n\n" if ep.last_action_text else "")
            + f"Turn {ep.q_turns + 1} of {self.max_turns_per_q}. If a fact above answers the "
              "current question, reply <answer>that fact</answer>. Otherwise reply with one new "
              "<search>...</search>."
        )
        w.append(self._msg("user", user), False)
        return w

    def _finish(self, ep, f1, em, answered, win_tokens):
        ep.records.append(QRec(ep.sid, ep.qi, f1, em, answered, win_tokens, len(ep.store)))
        ep.qi += 1
        ep.q_turns = 0
        ep.last_action_text = ""
        if ep.qi >= len(ep.questions):
            ep.done = True
        else:
            ep.env = SearchEnv(ep.questions[ep.qi], ep.searcher,
                               word_floor=ep.cfg.obs_word_floor, max_docs=ep.cfg.obs_max_docs)

    def _admit(self, ep, obs, before, question):
        """Store claims. m1/m2: all atomized claims (store liberally). oracle: gold docs only."""
        if self.oracle:
            sp = set(t.strip().lower() for t in ep.questions[ep.qi].get("sp_titles", []))
            claims = []
            for i in ep.env.retrieved - before:
                title, txt = self.searcher.docs[i]
                if title.strip().lower() in sp:
                    claims += atomize(f"<information>Title: {title}\n{txt}</information>")
            confs = [1.0] * len(claims)
        else:
            claims = atomize(obs)
            if self.mem_mode == "m2" and claims:
                dec = self.cascade.admission([(question, c) for c in claims])
                confs = [p_admit for (_, _, p_admit) in dec]   # confidence, not a gate
            else:
                confs = [1.0] * len(claims)
        ep.store.extend(claims)
        ep.conf.extend(confs)

    def run(self, sessions_qs) -> List[QRec]:
        cfg = self.cfg
        if self.mem_mode == "m2" or self.oracle:
            self.cascade.to(self.device)
        eps = [_MEp(i, qs, self.searcher, cfg) for i, qs in enumerate(sessions_qs)]

        while True:
            active = [e for e in eps if not e.done]
            if not active:
                break
            for e in active:
                e.win = self._acting_window(e)
                if len(e.win.ids) > cfg.C - cfg.T_comp:
                    # retrieval overflow (rare: k claims); shrink k by finishing with what we have
                    self._finish(e, 0.0, 0.0, False, len(e.win.ids))
            active = [e for e in eps if not e.done]
            if not active:
                break
            prompts = [e.win.ids + self.a_header for e in active]
            outs = self._generate(prompts, cfg.max_new_turn)
            for e, out in zip(active, outs):
                kept, text = self._truncate_at_tag(out)
                m_s = SearchEnv.SEARCH_RE.search(text)
                e.last_action_text = (f"Your last search: {m_s.group(1).strip()[:120]}"
                                      if m_s else "(no valid tool tag - use one now)")
                before = set(e.env.retrieved)
                obs, done = e.env.step(text)
                e.q_turns += 1
                if done:
                    f1, em = e.env.reward()
                    self._finish(e, f1, em, True, len(e.win.ids))
                elif obs is not None:
                    self._admit(e, obs, before, e.questions[e.qi]["question"])
                    if e.q_turns >= self.max_turns_per_q:
                        self._finish(e, 0.0, 0.0, False, len(e.win.ids))

        recs = []
        for e in eps:
            recs.extend(e.records)
        if self.mem_mode == "m2" or self.oracle:
            self.cascade.to("cpu")
            torch.cuda.empty_cache()
        return recs
