"""Rollout engine for the EDL-gated belief-state agent.

Differences vs the compaction engine (rollout.py):
- No compaction and no free-form summaries. The acting context each turn is
  rebuilt from scratch: system + goal + serialized belief state + last action.
- Raw observations NEVER enter the acting context; they are atomized and gated
  through the frozen EDL cascade into the belief state.
- Every turn is generated under its own window => one training segment per turn
  (the shared PPO trainer's segment machinery applies unchanged).
- Optional step-wise shaping reward (training only): +shaping_bonus the first
  time a search retrieves a document whose title is one of the episode's
  gold supporting titles (sp_titles).
"""

from typing import List

import torch

from .belief import BeliefState, atomize, get_atomizer
from .env import SearchEnv
from .prompts import SYSTEM_PROMPT_BELIEF
from .rollout import Rollout, RolloutEngine, Window


class _BEp:
    def __init__(self, example, searcher, cfg, word_floor=300, max_docs=4):
        self.env = SearchEnv(example, searcher, word_floor=word_floor, max_docs=max_docs)
        self.state = BeliefState(soft=getattr(cfg, "belief_soft", False),
                                 budget_words=getattr(cfg, "belief_budget_words", 380))
        self.question = example["question"]
        self.sp_titles = set(t.strip().lower() for t in example.get("sp_titles", []))
        self.sp_seen = set()
        self.windows: List[Window] = []
        self.seg_shaped: List[float] = []
        self.last_action_text = ""
        self.n_turns = 0
        self.done = False
        self.answered = False
        self.stopped_budget = False


class BeliefRolloutEngine(RolloutEngine):
    """Reuses generation/token utilities from RolloutEngine; replaces the loop."""

    def __init__(self, model, tokenizer, cfg, searcher, cascade, device="cuda",
                 shaping_bonus: float = 0.0):
        super().__init__(model, tokenizer, cfg, searcher, device=device)
        self.cascade = cascade
        self.shaping_bonus = shaping_bonus
        self.atomize_fn = get_atomizer(cfg)
        self.answer_gate = getattr(cfg, "answer_gate", False)
        self.answer_gate_tau = getattr(cfg, "answer_gate_tau", 0.5)
        nothink = "\n/no_think" if getattr(cfg, "no_think", False) else ""
        self.sys_ids_belief = self._msg("system", SYSTEM_PROMPT_BELIEF + nothink)

    def _state_supports_answer(self, ep) -> bool:
        """Evidential answer-gate: block <answer> unless a belief is admission-relevant to the goal."""
        if not ep.state.beliefs:
            return False
        dec = self.cascade.admission([(ep.question, b.text) for b in ep.state.beliefs])
        return any(p_admit >= self.answer_gate_tau for (_, _, p_admit) in dec)

    def _acting_window(self, ep: _BEp) -> Window:
        w = Window()
        w.append(self.sys_ids_belief, False)
        user = (
            f"Goal: {ep.question}\n\n"
            f"Verified beliefs so far:\n{ep.state.serialize()}\n\n"
            + (f"{ep.last_action_text}\n\n" if ep.last_action_text else "")
            + f"Turn {ep.n_turns + 1} of {self.cfg.max_turns}. "
            "If a belief above contains the fact the goal asks for, reply "
            "<answer>that fact</answer>. Otherwise reply with one new "
            "<search>...</search> using different words than before."
        )
        w.append(self._msg("user", user), False)
        return w

    def run(self, examples: List[dict]) -> List[Rollout]:
        cfg = self.cfg
        # gating heads resident only for the rollout; freed before the caller's
        # PPO update so policy+critic residency is not pushed over the edge
        self.cascade.to(self.device)
        eps = [_BEp(ex, self.searcher, cfg, cfg.obs_word_floor, cfg.obs_max_docs) for ex in examples]

        while True:
            active = [ep for ep in eps if not ep.done]
            if not active:
                break
            for ep in active:
                ep.win = self._acting_window(ep)
                # belief-state overflow: evict lowest-value beliefs until the
                # serialized acting context fits the budget (analog of the
                # paper's k-recent auto-reduction; state is bounded by design)
                while len(ep.win.ids) > cfg.C - cfg.T_comp and ep.state.evict_one():
                    ep.win = self._acting_window(ep)
                if len(ep.win.ids) > cfg.C - cfg.T_comp:
                    ep.done = True
                    ep.stopped_budget = True
            active = [ep for ep in eps if not ep.done]
            if not active:
                break
            prompts = [ep.win.ids + self.a_header for ep in active]
            outs = self._generate(prompts, cfg.max_new_turn)

            gate_batch = []  # (ep, claims)
            for ep, out in zip(active, outs):
                kept, text = self._truncate_at_tag(out)
                ep.win.append(self.a_header, False)
                ep.win.append(kept, True)
                ep.win.append(self.a_footer, False)
                ep.windows.append(ep.win)
                ep.seg_shaped.append(0.0)
                m_s = SearchEnv.SEARCH_RE.search(text)
                if m_s:
                    ep.last_action_text = f"Your last search: {m_s.group(1).strip()[:120]}"
                else:
                    ep.last_action_text = "(your previous reply had no valid tool tag - use one now)"
                before = set(ep.env.retrieved)
                obs, done = ep.env.step(text)
                ep.n_turns += 1
                if done and self.answer_gate and not self._state_supports_answer(ep):
                    # evidential answer-gate (training): block under-evidenced answer -> the policy
                    # learns to gather sufficient evidence before answering. Not terminal here;
                    # if turns run out below, the episode ends unanswered (reward 0).
                    ep.env.answer_text = None
                    ep.last_action_text = ("(Insufficient evidence in your beliefs to answer yet - "
                                           "search for supporting facts before answering.)")
                elif done:
                    ep.done = True
                    ep.answered = True
                elif obs is not None:
                    if self.shaping_bonus > 0:
                        new_titles = {
                            self.searcher.docs[i][0].strip().lower()
                            for i in ep.env.retrieved - before
                        }
                        hits = (new_titles & ep.sp_titles) - ep.sp_seen
                        if hits:
                            ep.sp_seen |= hits
                            ep.seg_shaped[-1] += self.shaping_bonus * len(hits)
                    gate_batch.append((ep, self.atomize_fn(obs)))
                if ep.n_turns >= cfg.max_turns:
                    ep.done = True

            for ep, claims in gate_batch:
                if not ep.done or ep.answered:
                    ep.state.update(claims, self.cascade, ep.question, ep.n_turns)

        rollouts = []
        for ep in eps:
            f1, em = ep.env.reward()
            keep = [(w, s) for w, s in zip(ep.windows, ep.seg_shaped) if w.n_opt > 0]
            st = ep.state.stats()
            rollouts.append(
                Rollout(
                    windows=[w for w, _ in keep],
                    reward=f1,
                    f1=f1,
                    em=em,
                    answered=ep.answered,
                    stopped_budget=ep.stopped_budget,
                    n_compactions=0,
                    n_turns=ep.n_turns,
                    summaries=[],
                    question=ep.question,
                    gold=ep.env.gold,
                    pred=ep.env.answer_text,
                    seg_shaped=[s for _, s in keep],
                    belief_stats=st,
                )
            )
        self.cascade.to("cpu")
        torch.cuda.empty_cache()
        return rollouts
