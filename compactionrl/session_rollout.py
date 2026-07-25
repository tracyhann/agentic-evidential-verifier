"""Multi-question-session rollout: pose K questions sequentially in ONE persistent,
compacting context. Tests long-horizon context management on a 5090 without needing
huge windows -- the horizon is in the turn/question count, windows stay <= C.

Per-question accuracy is recorded WITH its session position, so we can see whether the
compaction baseline degrades as accumulated context grows (does its summary forget /
does prior-question clutter distract?).

Compaction arm reuses RolloutEngine's _compact/_build_resume_window over the whole
growing window. Truncation arm (no compaction) just stops when the budget is hit.
"""
from dataclasses import dataclass, field
from typing import List

import torch

from .env import SearchEnv
from .prompts import SYSTEM_PROMPT
from .rollout import RolloutEngine, Window


@dataclass
class QRec:
    session: int
    pos: int            # question index within the session (0 = first)
    f1: float
    em: float
    answered: bool
    win_tokens: int     # window length when this question was answered
    n_comp: int         # compactions accumulated in the session so far


class _Sess:
    def __init__(self, sid, questions, searcher, cfg):
        self.sid = sid
        self.questions = questions
        self.searcher = searcher
        self.cfg = cfg
        self.qi = 0
        self.win = Window()
        self.steps = []            # (assistant_chunk, obs_chunk) for k-recent replay
        self.n_comp = 0
        self.q_turns = 0           # turns spent on the current question
        self.records: List[QRec] = []
        self.done = False
        self.env = SearchEnv(questions[0], searcher,
                             word_floor=cfg.obs_word_floor, max_docs=cfg.obs_max_docs)


class SessionEngine(RolloutEngine):
    """compaction=True -> summarize the whole growing window on budget; else stop."""

    def __init__(self, *a, max_turns_per_q=6, **k):
        super().__init__(*a, **k)
        self.max_turns_per_q = max_turns_per_q

    def _q_user(self, sess):
        n = sess.qi + 1
        return self._msg("user", f"Question {n}: {sess.questions[sess.qi]['question']}")

    def _finish_question(self, sess, f1, em, answered):
        sess.records.append(QRec(sess.sid, sess.qi, f1, em, answered,
                                 len(sess.win.ids), sess.n_comp))
        sess.qi += 1
        sess.q_turns = 0
        if sess.qi >= len(sess.questions):
            sess.done = True
            return
        # next question shares the SAME window (persistent context)
        sess.env = SearchEnv(sess.questions[sess.qi], sess.searcher,
                             word_floor=sess.cfg.obs_word_floor, max_docs=sess.cfg.obs_max_docs)
        sess.win.append(self._q_user(sess), False)

    def run(self, sessions_qs) -> List[QRec]:
        cfg = self.cfg
        sess = [_Sess(i, qs, self.searcher, cfg) for i, qs in enumerate(sessions_qs)]
        for s in sess:
            s.win.append(self.sys_ids, False)
            s.win.append(self._q_user(s), False)

        while True:
            active = [s for s in sess if not s.done]
            if not active:
                break
            # budget check -> compact (compaction arm) or fail the current question
            need_comp = []
            for s in active:
                if cfg.C - len(s.win.ids) < cfg.T_comp:
                    if not cfg.compaction or s.n_comp >= cfg.max_compactions * len(s.questions):
                        # cannot make room: current question fails, move on
                        self._finish_question(s, 0.0, 0.0, False)
                    else:
                        need_comp.append(s)
            if need_comp:
                self._compact_sessions(need_comp)
            active = [s for s in sess if not s.done]
            if not active:
                break

            prompts = [s.win.ids + self.a_header for s in active]
            outs = self._generate(prompts, cfg.max_new_turn)
            for s, out in zip(active, outs):
                kept, text = self._truncate_at_tag(out)
                s.win.append(self.a_header, False)
                s.win.append(kept, True)
                s.win.append(self.a_footer, False)
                a_chunk = self.a_header + kept + self.a_footer
                obs, done = s.env.step(text)
                s.q_turns += 1
                if done:
                    f1, em = s.env.reward()
                    self._finish_question(s, f1, em, True)
                elif obs is not None:
                    o_ids = self._msg("user", obs)
                    s.win.append(o_ids, False)
                    s.steps.append((a_chunk, o_ids))
                    if s.q_turns >= self.max_turns_per_q:
                        self._finish_question(s, 0.0, 0.0, False)

        recs = []
        for s in sess:
            recs.extend(s.records)
        return recs

    def _compact_sessions(self, sessions):
        prompts = [s.win.ids + self.qsum_ids + self.a_header for s in sessions]
        outs = self._generate(prompts, self.cfg.max_new_summary)
        for s, out in zip(sessions, outs):
            s.win.append(self.qsum_ids, False)
            s.win.append(self.a_header, False)
            s.win.append(out, True)
            s.win.append(self.a_footer, False)
            s.n_comp += 1
            summary = self.tok.decode(out).strip()
            # rebuild window: system + summary + current unanswered question + k-recent steps
            k = self.cfg.k_recent
            while True:
                w = Window()
                w.append(self.sys_ids, False)
                from .prompts import U_RESUME
                w.append(self._msg("user", U_RESUME.format(summary=summary)), False)
                w.append(self._q_user(s), False)
                for a_ids, o_ids in (s.steps[len(s.steps) - k:] if k > 0 else []):
                    w.append(a_ids, False)
                    w.append(o_ids, False)
                if len(w.ids) <= self.cfg.C - self.cfg.T_comp or k == 0:
                    break
                k -= 1
            s.win = w
