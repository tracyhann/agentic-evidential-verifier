"""Idea #3: train the belief policy IN the session regime (persistent, accumulating, evicting state
across K questions), instead of single-question episodes. Fixes the train/test mismatch: the eval is
k=16 sessions but every belief policy so far was trained single-question, so it never learned
eviction-aware, cross-question behaviour.

Reuses SessionBeliefEngine's turn machinery (acting window, gated update, soft eviction, optional
derived beliefs) and adds trainable-window collection: each turn's generated span is one PPO segment,
and each QUESTION emits one Rollout whose reward is that question's F1. The persistent BeliefState is
shared across all questions in a session, so the policy is optimised under the real long-horizon
dynamics. train.py's flat batch is chunked into sessions of `session_k`; rollout count is unchanged.
"""
from typing import List

import torch

from .belief import atomize
from .env import SearchEnv
from .rollout import Rollout, Window
from .session_belief import SessionBeliefEngine, _SBEp


class SessionBeliefTrainEngine(SessionBeliefEngine):
    def __init__(self, *a, session_k: int = 8, **k):
        super().__init__(*a, **k)
        self.session_k = session_k

    def run(self, examples: List[dict]) -> List[Rollout]:
        cfg = self.cfg
        self.cascade.to(self.device)
        # chunk the flat training batch into sessions of session_k (drop a short tail)
        K = self.session_k
        sessions = [examples[i:i + K] for i in range(0, len(examples), K)]
        sessions = [s for s in sessions if len(s) == K]
        eps = [_SBEp(i, qs, self.searcher, cfg) for i, qs in enumerate(sessions)]
        for e in eps:
            e.cur_windows: List[Window] = []   # trainable windows for the current question
        rollouts: List[Rollout] = []

        def emit(e, f1, em, answered):
            keep = [w for w in e.cur_windows if w.n_opt > 0]
            if keep:
                rollouts.append(Rollout(
                    windows=keep, reward=f1, f1=f1, em=em, answered=answered,
                    stopped_budget=False, n_compactions=0, n_turns=e.q_turns, summaries=[],
                    question=e.questions[e.qi]["question"], gold=e.env.gold, pred=e.env.answer_text,
                    seg_shaped=[0.0] * len(keep), belief_stats=e.state.stats(),
                ))
            e.cur_windows = []

        def finish(e, f1, em, answered):
            emit(e, f1, em, answered)
            e.qi += 1
            e.q_turns = 0
            e.last_action_text = ""
            if e.qi >= len(e.questions):
                e.done = True
            else:
                e.env = SearchEnv(e.questions[e.qi], e.searcher,
                                  word_floor=cfg.obs_word_floor, max_docs=cfg.obs_max_docs)

        while True:
            active = [e for e in eps if not e.done]
            if not active:
                break
            for e in active:
                e.win = self._acting_window(e)
                while len(e.win.ids) > cfg.C - cfg.T_comp and e.state.evict_one():
                    e.win = self._acting_window(e)
                if len(e.win.ids) > cfg.C - cfg.T_comp:
                    finish(e, 0.0, 0.0, False)
            active = [e for e in eps if not e.done]
            if not active:
                break

            prompts = [e.win.ids + self.a_header for e in active]
            outs = self._generate(prompts, cfg.max_new_turn)
            gate_batch = []
            for e, out in zip(active, outs):
                kept, text = self._truncate_at_tag(out)
                # record the trainable segment for this turn
                e.win.append(self.a_header, False)
                e.win.append(kept, True)
                e.win.append(self.a_footer, False)
                e.cur_windows.append(e.win)
                m_s = SearchEnv.SEARCH_RE.search(text)
                e.last_action_text = (f"Your last search: {m_s.group(1).strip()[:120]}"
                                      if m_s else "(no valid tool tag - use one now)")
                obs, done = e.env.step(text)
                e.q_turns += 1
                if done and self.answer_gate and not self._state_supports_answer(e):
                    e.env.answer_text = None
                    e.last_action_text = ("(Insufficient evidence in your beliefs to answer yet - "
                                          "search for supporting facts before answering.)")
                    if e.q_turns >= self.max_turns_per_q:
                        finish(e, 0.0, 0.0, False)
                elif done:
                    f1, em = e.env.reward()
                    finish(e, f1, em, True)
                elif obs is not None:
                    gate_batch.append((e, atomize(obs) if not self.oracle else []))
                    if e.q_turns >= self.max_turns_per_q:
                        finish(e, 0.0, 0.0, False)
            for e, claims in gate_batch:
                if not e.done and e.qi < len(e.questions):
                    e.state.update(claims, self.cascade, e.questions[e.qi]["question"], e.q_turns)
            if self.derived:
                self._synthesize([e for e in eps if not e.done])

        self.cascade.to("cpu")
        torch.cuda.empty_cache()
        return rollouts
