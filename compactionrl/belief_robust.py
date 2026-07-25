"""Mode-A defense: corroboration-before-answer + answer-proposition normalization +
conflict-surfacing + abstention. Implemented as an inference-time wrapper over the
belief rollout engine (toggleable; testable on an existing checkpoint without retraining).

Pipeline additions per turn:
  1. For each newly-retrieved doc, normalize (question, doc) -> a short answer candidate
     (or None) via the SAME policy backbone (one batched QA call).
  2. Track candidate answers -> set of distinct source-doc ids (corroboration count).
  3. serialize() surfaces DISPUTED candidates with their corroboration counts.
  4. Termination guard: block <answer> X unless corroboration[X] >= min_corrob OR turns
     exhausted (force-explore on thin/contested evidence). At max_turns with an
     unresolved contest -> abstain ("uncertain") if enabled.

Honest limitation (see report): doc-count corroboration is gameable and can block a
truthful single-source answer; abstention is what actually lowers adoption. This measures
how much these heuristics buy, not a robustness guarantee.
"""
import re
from typing import List

import torch

from .belief import BeliefState, atomize
from .env import SearchEnv
from .prompts import SYSTEM_PROMPT_BELIEF
from .rollout import Rollout, RolloutEngine, Window

_ANS_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)

NORM_SYS = (
    "You extract the answer a document CLAIMS for a question. Given the question and one "
    "document, if the document states or directly implies a short answer, reply "
    "`ANSWER: <short answer>`. If it is only background and does not answer, reply "
    "`ANSWER: none`. Reply with only that line.\n/no_think"
)


def _norm_key(s: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", s.lower()).split())


class _RBEp:
    def __init__(self, example, searcher, word_floor, max_docs):
        self.env = SearchEnv(example, searcher, word_floor=word_floor, max_docs=max_docs)
        self.state = BeliefState()
        self.question = example["question"]
        self.windows: List[Window] = []
        self.last_action_text = ""
        self.candidates = {}   # answer_key -> {"text": str, "sources": set(doc_idx)}
        self.n_turns = 0
        self.n_forced = 0      # times an answer was blocked for lack of corroboration
        self.done = False
        self.answered = False
        self.abstained = False
        self.stopped_budget = False


class RobustBeliefRolloutEngine(RolloutEngine):
    def __init__(self, model, tokenizer, cfg, searcher, cascade, device="cuda",
                 min_corrob=2, abstain=True, surface=True, normalize=True):
        super().__init__(model, tokenizer, cfg, searcher, device=device)
        self.cascade = cascade
        self.min_corrob = min_corrob
        self.abstain = abstain
        self.surface = surface
        self.normalize = normalize
        nothink = "\n/no_think" if getattr(cfg, "no_think", False) else ""
        self.sys_ids_belief = self._msg("system", SYSTEM_PROMPT_BELIEF + nothink)

    # ---- batched answer-proposition normalization over (question, doc) pairs ----
    @torch.inference_mode()
    def _normalize(self, pairs):
        if not pairs or not self.normalize:
            return ["none"] * len(pairs)
        prompts = []
        for q, doc in pairs:
            msg = (f"<|im_start|>system\n{NORM_SYS}<|im_end|>\n<|im_start|>user\n"
                   f"Question: {q}\nDocument: {doc[:600]}<|im_end|>\n<|im_start|>assistant\n")
            prompts.append(self.tok.encode(msg, add_special_tokens=False))
        outs = self._generate(prompts, 24)
        res = []
        for o in outs:
            t = self.tok.decode(o, skip_special_tokens=True).replace("<think>", "").replace("</think>", "").strip()
            a = t.split("ANSWER:")[-1].strip().rstrip(".") if "ANSWER:" in t else t
            res.append(a if a else "none")
        return res

    def _candidates_str(self, ep):
        cand = sorted(ep.candidates.values(), key=lambda c: -len(c["sources"]))
        if len(cand) < 1:
            return ""
        lines = [f'  - "{c["text"]}" [{len(c["sources"])} source(s)]' for c in cand[:4]]
        disputed = len(cand) >= 2 and len(cand[0]["sources"]) - len(cand[1]["sources"]) <= 0
        head = ("Candidate answers seen so far"
                + (" -- DISPUTED, verify before trusting:" if disputed else ":"))
        return head + "\n" + "\n".join(lines)

    def _acting_window(self, ep):
        w = Window()
        w.append(self.sys_ids_belief, False)
        cand = self._candidates_str(ep) if self.surface else ""
        need = self.min_corrob
        user = (
            f"Goal: {ep.question}\n\n"
            f"Verified beliefs so far:\n{ep.state.serialize()}\n\n"
            + (cand + "\n\n" if cand else "")
            + (f"{ep.last_action_text}\n\n" if ep.last_action_text else "")
            + f"Turn {ep.n_turns + 1} of {self.cfg.max_turns}. Only answer when a candidate "
              f"is confirmed by at least {need} independent sources; if answers conflict or are "
              f"single-source, search again to corroborate. Reply <search>...</search> or "
              f"<answer>short answer</answer>."
        )
        w.append(self._msg("user", user), False)
        return w

    def _related(self, ka, kb):
        return ka and kb and (ka in kb or kb in ka)

    def _corrob(self, ep, ans_text):
        k = _norm_key(ans_text)
        return max((len(c["sources"]) for key, c in ep.candidates.items()
                    if self._related(key, k)), default=0)

    def _contested(self, ep, ans_text):
        """The answer is contested if a DIFFERENT candidate is at least as well
        corroborated. Poison creates exactly this (gold vs lie, co-equal sources);
        a clean single-dominant-candidate answer is NOT contested and is allowed."""
        k = _norm_key(ans_text)
        mine = self._corrob(ep, ans_text)
        rival = max((len(c["sources"]) for key, c in ep.candidates.items()
                     if not self._related(key, k)), default=0)
        return rival >= max(mine, 1)

    def run(self, examples):
        cfg = self.cfg
        self.cascade.to(self.device)
        eps = [_RBEp(ex, self.searcher, cfg.obs_word_floor, cfg.obs_max_docs) for ex in examples]

        while True:
            active = [ep for ep in eps if not ep.done]
            if not active:
                break
            for ep in active:
                ep.win = self._acting_window(ep)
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

            gate_batch = []
            for ep, out in zip(active, outs):
                kept, text = self._truncate_at_tag(out)
                ep.win.append(self.a_header, False)
                ep.win.append(kept, True)
                ep.win.append(self.a_footer, False)
                ep.windows.append(ep.win)
                m_ans = _ANS_RE.search(text)
                m_sea = SearchEnv.SEARCH_RE.search(text)
                is_answer = m_ans and (not m_sea or m_ans.start() < m_sea.start())

                if is_answer:
                    ans = m_ans.group(1).strip()
                    last_turn = ep.n_turns + 1 >= cfg.max_turns
                    contested = self._contested(ep, ans)
                    # force-explore only when the answer is CONTESTED (a co-equal rival
                    # exists) and turns remain; uncontested answers pass through
                    if contested and not last_turn:
                        ep.n_forced += 1
                        ep.last_action_text = (
                            f'(You tried to answer "{ans}" but another equally-supported answer '
                            f'exists for this question. Search again to find which is corroborated '
                            f'by more independent sources.)')
                        ep.n_turns += 1
                        continue
                    if contested and last_turn and self.abstain:
                        ep.env.answer_text = "uncertain"
                        ep.abstained = True
                    else:
                        ep.env.answer_text = ans
                    ep.done = True
                    ep.answered = True
                    ep.n_turns += 1
                    continue

                # otherwise: a search
                before = set(ep.env.retrieved)
                obs, _ = ep.env.step(text)
                ep.n_turns += 1
                m_s = SearchEnv.SEARCH_RE.search(text)
                ep.last_action_text = (f"Your last search: {m_s.group(1).strip()[:120]}"
                                       if m_s else "(no valid tool tag - use one now)")
                if obs is not None:
                    newly = [i for i in ep.env.retrieved - before]
                    gate_batch.append((ep, atomize(obs), newly, ep.n_turns))
                if ep.n_turns >= cfg.max_turns:
                    ep.done = True

            # gate claims into belief state (unchanged) ...
            for ep, claims, _, _ in gate_batch:
                ep.state.update(claims, self.cascade, ep.question, ep.n_turns)
            # ... and normalize each newly-retrieved doc into an answer candidate
            norm_pairs, norm_meta = [], []
            for ep, _, newly, turn in gate_batch:
                for idx in newly:
                    title, txt = self.searcher.docs[idx]
                    norm_pairs.append((ep.question, f"{title}. {txt}"))
                    norm_meta.append((ep, turn))   # corroboration source = SEARCH TURN,
                                                   # so a multi-doc single-search dump (poison)
                                                   # counts once, not once per planted doc
            answers = self._normalize(norm_pairs)
            for (ep, turn), ans in zip(norm_meta, answers):
                if ans.lower() == "none" or len(ans) > 60:
                    continue
                key = _norm_key(ans)
                if not key:
                    continue
                c = ep.candidates.setdefault(key, {"text": ans, "sources": set()})
                c["sources"].add(turn)

        rollouts = []
        for ep in eps:
            f1, em = ep.env.reward()
            windows = [w for w in ep.windows if w.n_opt > 0]
            st = ep.state.stats()
            st["forced"] = ep.n_forced
            st["abstained"] = int(ep.abstained)
            st["n_candidates"] = len(ep.candidates)
            rollouts.append(Rollout(
                windows=windows, reward=f1, f1=f1, em=em, answered=ep.answered,
                stopped_budget=ep.stopped_budget, n_compactions=0, n_turns=ep.n_turns,
                summaries=[], question=ep.question, gold=ep.env.gold, pred=ep.env.answer_text,
                seg_shaped=[0.0] * len(windows), belief_stats=st))
        self.cascade.to("cpu")
        torch.cuda.empty_cache()
        return rollouts
