"""Multi-question-session rollout for the EDL belief-state agent.

Counterpart to session_rollout.SessionEngine (compaction) for the same long-horizon test:
K questions in one session sharing ONE persistent, bounded belief state. Where compaction
carries a lossy running summary, this carries a structured, gated belief list that evicts by
(mass, recency) -- so old-question beliefs age out while recent-question evidence is retained.

Hypothesis under test: does the structured belief state degrade LESS by session position than
the running summary?
"""
from dataclasses import dataclass
from typing import List

import torch

from .belief import BeliefState, atomize, get_atomizer
from .env import SearchEnv
from .prompts import SYSTEM_PROMPT_BELIEF
from .rollout import RolloutEngine, Window
from .session_rollout import QRec


class _SBEp:
    def __init__(self, sid, questions, searcher, cfg):
        self.sid = sid
        self.questions = questions
        self.searcher = searcher
        self.cfg = cfg
        self.qi = 0
        self.state = BeliefState(soft=getattr(cfg, "belief_soft", False),
                                 budget_words=getattr(cfg, "belief_budget_words", 380))  # PERSISTS across the session
        self.last_action_text = ""
        self.q_turns = 0
        self.synth_qi = -1        # last question index a derived belief was synthesized for
        self.records: List[QRec] = []
        self.done = False
        self.env = SearchEnv(questions[0], searcher,
                             word_floor=cfg.obs_word_floor, max_docs=cfg.obs_max_docs)


class SessionBeliefEngine(RolloutEngine):
    def __init__(self, model, tokenizer, cfg, searcher, cascade, device="cuda",
                 max_turns_per_q=6, oracle=False):
        super().__init__(model, tokenizer, cfg, searcher, device=device)
        self.cascade = cascade
        self.max_turns_per_q = max_turns_per_q
        self.oracle = oracle
        self.atomize_fn = get_atomizer(cfg)
        self.answer_gate = getattr(cfg, "answer_gate", False)
        self.answer_gate_tau = getattr(cfg, "answer_gate_tau", 0.5)
        self.derived = getattr(cfg, "derived_beliefs", False)
        nothink = "\n/no_think" if getattr(cfg, "no_think", False) else ""
        self.sys_ids_belief = self._msg("system", SYSTEM_PROMPT_BELIEF + nothink)

    def _synthesize(self, eps):
        """Derived beliefs: for episodes with >=3 beliefs and no synthesis yet this question, have
        the policy write ONE sentence combining the beliefs to address the current question, stored
        as a high-mass derived belief (survives eviction; gives the atomic store cross-fact synthesis)."""
        from .belief import Belief
        cand = [e for e in eps if not e.done and e.synth_qi != e.qi and len(e.state.beliefs) >= 3]
        if not cand:
            return
        nothink = "\n/no_think" if getattr(self.cfg, "no_think", False) else ""
        prompts = []
        for e in cand:
            facts = "\n".join(f"- {b.text}" for b in e.state.beliefs)
            q = e.questions[e.qi]["question"]
            sysmsg = ("Combine the facts into ONE concise sentence that states what they jointly imply "
                      "about the question. Do not add new information." + nothink)
            m = (f"<|im_start|>system\n{sysmsg}<|im_end|>\n<|im_start|>user\nQuestion: {q}\n\nFacts:\n"
                 f"{facts}<|im_end|>\n<|im_start|>assistant\n")
            prompts.append(self.tok.encode(m, add_special_tokens=False))
        outs = self._generate(prompts, 60)
        for e, out in zip(cand, outs):
            _, text = self._truncate_at_tag(out)
            text = text.strip().replace("\n", " ")[:300]
            if len(text.split()) >= 4:
                e.state._append(Belief(f"[synthesis] {text}", mass=3, turn=e.q_turns))
            e.synth_qi = e.qi

    def _state_supports_answer(self, ep) -> bool:
        """Evidential answer-gate: is there a belief the admission head deems relevant to the
        current question (p_admit >= tau)? If not, the state is under-evidenced and an <answer>
        should be blocked in favour of another search."""
        if not ep.state.beliefs:
            return False
        q = ep.questions[ep.qi]["question"]
        dec = self.cascade.admission([(q, b.text) for b in ep.state.beliefs])
        return any(p_admit >= self.answer_gate_tau for (_, _, p_admit) in dec)

    def _acting_window(self, ep):
        w = Window()
        w.append(self.sys_ids_belief, False)
        q = ep.questions[ep.qi]["question"]
        user = (
            f"Question {ep.qi + 1}: {q}\n\n"
            f"Verified beliefs so far:\n{ep.state.serialize()}\n\n"
            + (f"{ep.last_action_text}\n\n" if ep.last_action_text else "")
            + f"Turn {ep.q_turns + 1} of {self.max_turns_per_q}. If a belief above answers the "
              "current question, reply <answer>that fact</answer>. Otherwise reply with one new "
              "<search>...</search>."
        )
        w.append(self._msg("user", user), False)
        return w

    def _finish(self, ep, f1, em, answered, win_tokens):
        ep.records.append(QRec(ep.sid, ep.qi, f1, em, answered, win_tokens,
                               ep.state.n_admitted))  # store cumulative admitted as "n_comp" slot
        ep.qi += 1
        ep.q_turns = 0
        ep.last_action_text = ""
        if ep.qi >= len(ep.questions):
            ep.done = True
        else:
            ep.env = SearchEnv(ep.questions[ep.qi], ep.searcher,
                               word_floor=ep.cfg.obs_word_floor, max_docs=ep.cfg.obs_max_docs)

    def run(self, sessions_qs) -> List[QRec]:
        cfg = self.cfg
        self.cascade.to(self.device)
        eps = [_SBEp(i, qs, self.searcher, cfg) for i, qs in enumerate(sessions_qs)]

        while True:
            active = [e for e in eps if not e.done]
            if not active:
                break
            for e in active:
                e.win = self._acting_window(e)
                while len(e.win.ids) > cfg.C - cfg.T_comp and e.state.evict_one():
                    e.win = self._acting_window(e)
                if len(e.win.ids) > cfg.C - cfg.T_comp:
                    self._finish(e, 0.0, 0.0, False, len(e.win.ids))
            active = [e for e in eps if not e.done]
            if not active:
                break

            prompts = [e.win.ids + self.a_header for e in active]
            outs = self._generate(prompts, cfg.max_new_turn)
            gate_batch = []
            for e, out in zip(active, outs):
                kept, text = self._truncate_at_tag(out)
                m_s = SearchEnv.SEARCH_RE.search(text)
                e.last_action_text = (f"Your last search: {m_s.group(1).strip()[:120]}"
                                      if m_s else "(no valid tool tag - use one now)")
                before = set(e.env.retrieved)
                obs, done = e.env.step(text)
                e.q_turns += 1
                if done and self.answer_gate and not self._state_supports_answer(e):
                    # evidential answer-gate: block a premature/under-evidenced answer and force
                    # another search (unless we are out of turns -> unanswered).
                    e.env.answer_text = None
                    e.last_action_text = ("(Insufficient evidence in your beliefs to answer yet - "
                                          "search for supporting facts before answering.)")
                    if e.q_turns >= self.max_turns_per_q:
                        self._finish(e, 0.0, 0.0, False, len(e.win.ids))
                    # else: episode stays active, gets another turn
                elif done:
                    f1, em = e.env.reward()
                    self._finish(e, f1, em, True, len(e.win.ids))
                elif obs is not None:
                    if self.oracle:
                        # ORACLE GATE: admit claims only from gold supporting docs (recall=1,
                        # precision=1), bypassing EDL_A -> upper bound on gate quality
                        sp = set(t.strip().lower() for t in e.questions[e.qi].get("sp_titles", []))
                        gold_claims = []
                        for i in e.env.retrieved - before:
                            title, txt = self.searcher.docs[i]
                            if title.strip().lower() in sp:
                                gold_claims += atomize(f"<information>Title: {title}\n{txt}</information>")
                        gate_batch.append((e, gold_claims))
                    else:
                        gate_batch.append((e, self.atomize_fn(obs)))
                    if e.q_turns >= self.max_turns_per_q:
                        self._finish(e, 0.0, 0.0, False, len(e.win.ids))
            for e, claims in gate_batch:
                if e.done:
                    continue
                if self.oracle:
                    # perfect admission -> append straight to beliefs (bounded, evicted);
                    # skip EDL merge/relate which are the components under test, keeping only
                    # the gate perfect
                    from compactionrl.belief import Belief
                    for c in claims:
                        e.state.beliefs.append(Belief(c, turn=e.q_turns))
                        e.state.n_admitted += 1
                        while len(e.state.beliefs) > 12:
                            e.state.evict_one()
                else:
                    e.state.update(claims, self.cascade, e.questions[e.qi]["question"], e.q_turns)
            if self.derived:
                self._synthesize(active)

        recs = []
        for e in eps:
            recs.extend(e.records)
        self.cascade.to("cpu")
        torch.cuda.empty_cache()
        return recs
