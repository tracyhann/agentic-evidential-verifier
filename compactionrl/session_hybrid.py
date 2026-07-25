"""Idea 5: hybrid state = learned soft prose (running summary) + structured retrievable index.

Concedes the finding that free-form compression is the right SUBSTRATE (compaction wins on
retention) and adds structure only where it demonstrably helps (query-conditioned retrieval of
specific facts). Acting context each turn = system + running summary (soft, carried across
questions) + top-k retrieved claims for the current question (from an unbounded store) + goal.

The running summary is refreshed by the policy when it grows too long (compaction-style), so the
prose substrate stays bounded while the external index preserves per-fact recall.
"""
from typing import List

import torch

from .env import SearchEnv
from .prompts import SYSTEM_PROMPT_BELIEF, Q_SUM
from .rollout import Window
from .session_memory import SessionMemoryEngine, _MEp

SUMMARY_MAX_CHARS = 700


class _HEp(_MEp):
    def __init__(self, sid, questions, searcher, cfg):
        super().__init__(sid, questions, searcher, cfg)
        self.summary = ""     # running soft-prose state, carried across questions


class SessionHybridEngine(SessionMemoryEngine):
    def _acting_window(self, ep):
        w = Window()
        w.append(self.sys_ids_belief, False)
        q = ep.questions[ep.qi]["question"]
        retrieved = self._retrieve(ep, q)
        facts = ("\n".join(f"{i+1}. {c}" for i, c in enumerate(retrieved))
                 if retrieved else "(none retrieved yet -- search)")
        summ = ep.summary if ep.summary else "(nothing summarized yet)"
        user = (
            f"Question {ep.qi + 1}: {q}\n\n"
            f"Running summary of the session so far:\n{summ}\n\n"
            f"Specific facts retrieved for THIS question:\n{facts}\n\n"
            + (f"{ep.last_action_text}\n\n" if ep.last_action_text else "")
            + f"Turn {ep.q_turns + 1} of {self.max_turns_per_q}. If the summary or a fact answers "
              "the question, reply <answer>that fact</answer>. Otherwise reply <search>...</search>."
        )
        w.append(self._msg("user", user), False)
        return w

    @torch.inference_mode()
    def _refresh_summaries(self, eps):
        """Batch-regenerate running summaries that have grown past the char budget."""
        need = [e for e in eps if len(e.summary) > SUMMARY_MAX_CHARS]
        if not need:
            return
        prompts = []
        for e in need:
            msg = (f"<|im_start|>system\nCondense the running notes below into <= 5 short lines, "
                   f"keeping each question's answer and key entities. Output only the condensed "
                   f"notes.\n/no_think<|im_end|>\n<|im_start|>user\n{e.summary}<|im_end|>\n"
                   f"<|im_start|>assistant\n")
            prompts.append(self.tok.encode(msg, add_special_tokens=False))
        outs = self._generate(prompts, self.cfg.max_new_summary)
        for e, o in zip(need, outs):
            t = self.tok.decode(o, skip_special_tokens=True).replace("<think>", "").replace("</think>", "").strip()
            if t:
                e.summary = t[:SUMMARY_MAX_CHARS]

    def _finish(self, ep, f1, em, answered, win_tokens):
        # append the just-answered question's takeaway to the running summary (soft state)
        if answered and ep.env.answer_text:
            ep.summary = (ep.summary + f"\nQ{ep.qi+1} ({ep.questions[ep.qi]['question'][:40]}...): "
                          f"{ep.env.answer_text}").strip()
        super()._finish(ep, f1, em, answered, win_tokens)

    def run(self, sessions_qs) -> List:
        # identical loop to SessionMemoryEngine but with periodic summary refresh; reuse via
        # a light override: swap the episode class and call the parent loop with a refresh hook.
        cfg = self.cfg
        if self.mem_mode == "m2" or self.oracle:
            self.cascade.to(self.device)
        eps = [_HEp(i, qs, self.searcher, cfg) for i, qs in enumerate(sessions_qs)]

        while True:
            active = [e for e in eps if not e.done]
            if not active:
                break
            self._refresh_summaries(active)
            for e in active:
                e.win = self._acting_window(e)
                if len(e.win.ids) > cfg.C - cfg.T_comp:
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
