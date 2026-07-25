"""Batched rollout engine with trainable context compaction (paper Sec. 4.1).

Token-exact: every context window is maintained as a running token-id sequence;
generated (optimized) tokens are recorded with an optimization mask so training
forwards reproduce the exact generation contexts.

A rollout is a list of context windows. Window boundaries are compaction events.
Execution turns and the summarization turn generated under the same window live
in one window record (the summary is the window's final generated span), which
preserves the paper's segment ordering sigma_1(exec), sigma_2(sum), sigma_3(exec), ...
"""

from dataclasses import dataclass, field
from typing import List, Optional

import torch

from .env import SearchEnv
from .prompts import SYSTEM_PROMPT, FIRST_USER, Q_SUM, U_RESUME


@dataclass
class Window:
    ids: List[int] = field(default_factory=list)
    opt: List[bool] = field(default_factory=list)
    shaped: float = 0.0          # step-wise shaping reward earned in this window (E1'/E3)

    def append(self, ids: List[int], optimized: bool):
        self.ids.extend(ids)
        self.opt.extend([optimized] * len(ids))

    @property
    def n_opt(self):
        return sum(self.opt)


@dataclass
class Rollout:
    windows: List[Window]
    reward: float = 0.0
    f1: float = 0.0
    em: float = 0.0
    answered: bool = False
    stopped_budget: bool = False
    n_compactions: int = 0
    n_turns: int = 0
    summaries: List[str] = field(default_factory=list)
    question: str = ""
    gold: str = ""
    pred: Optional[str] = None
    # EDL belief-state arms: per-window step-wise shaping rewards + gate stats
    seg_shaped: Optional[List[float]] = None
    belief_stats: Optional[dict] = None


class _Ep:
    """Mutable per-episode rollout state."""

    def __init__(self, example, searcher, word_floor=300, max_docs=4):
        self.env = SearchEnv(example, searcher, word_floor=word_floor, max_docs=max_docs)
        self.sp_titles = set(t.strip().lower() for t in example.get("sp_titles", []))
        self.sp_seen = set()
        self.win = Window()
        self.windows = [self.win]
        self.steps = []  # list of (assistant_chunk_ids, obs_chunk_ids) for k-recent replay
        self.n_turns = 0
        self.n_comp = 0
        self.done = False
        self.answered = False
        self.stopped_budget = False
        self.summaries = []


class RolloutEngine:
    def __init__(self, model, tokenizer, cfg, searcher, device="cuda", shaping_bonus=0.0):
        self.model = model
        self.shaping_bonus = shaping_bonus
        self.tok = tokenizer
        self.cfg = cfg
        self.searcher = searcher
        self.device = device
        t = tokenizer
        self.im_end = t.convert_tokens_to_ids("<|im_end|>")
        self.eot = t.eos_token_id
        self.pad_id = self.im_end
        self.a_header = t.encode("<|im_start|>assistant\n", add_special_tokens=False)
        self.a_footer = t.encode("<|im_end|>\n", add_special_tokens=False)
        nothink = "\n/no_think" if getattr(cfg, "no_think", False) else ""
        self.sys_ids = self._msg("system", SYSTEM_PROMPT + nothink)
        self.qsum_ids = self._msg("user", Q_SUM)

    def _msg(self, role, content):
        return self.tok.encode(
            f"<|im_start|>{role}\n{content}<|im_end|>\n", add_special_tokens=False
        )

    # ------------------------------------------------------------- generation
    @torch.inference_mode()
    def _generate(self, prompts: List[List[int]], max_new: int) -> List[List[int]]:
        """Left-padded batched sampling; returns per-seq new tokens trimmed at EOS.

        Chunked by cfg.gen_batch: at 4B, KV cache + prefill for batch 48+ OOMs."""
        gb = getattr(self.cfg, "gen_batch", 0) or len(prompts)
        if len(prompts) > gb:
            out = []
            for i in range(0, len(prompts), gb):
                out.extend(self._generate(prompts[i: i + gb], max_new))
            return out
        maxlen = max(len(p) for p in prompts)
        input_ids = torch.full((len(prompts), maxlen), self.pad_id, dtype=torch.long)
        attn = torch.zeros((len(prompts), maxlen), dtype=torch.long)
        for i, p in enumerate(prompts):
            input_ids[i, maxlen - len(p):] = torch.tensor(p, dtype=torch.long)
            attn[i, maxlen - len(p):] = 1
        input_ids, attn = input_ids.to(self.device), attn.to(self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = self.model.generate(
                input_ids=input_ids,
                attention_mask=attn,
                max_new_tokens=max_new,
                do_sample=True,
                temperature=self.cfg.temperature,
                top_p=self.cfg.top_p,
                top_k=self.cfg.top_k,
                pad_token_id=self.pad_id,
                eos_token_id=[self.im_end, self.eot],
            )
        res = []
        for i in range(len(prompts)):
            new = out[i, maxlen:].tolist()
            trimmed = []
            for tid in new:
                if tid in (self.im_end, self.eot):
                    break
                trimmed.append(tid)
            res.append(trimmed)
        return res

    def _truncate_at_tag(self, ids: List[int]):
        """Cut token list right after the first complete </search> or </answer>."""
        for j in range(len(ids)):
            text = self.tok.decode(ids[: j + 1])
            if "</search>" in text or "</answer>" in text:
                return ids[: j + 1], text
        return ids, self.tok.decode(ids)

    # ------------------------------------------------------------- compaction
    def _build_resume_window(self, ep: _Ep, summary_text: str) -> Window:
        cfg = self.cfg
        k = cfg.k_recent
        while True:
            w = Window()
            w.append(self.sys_ids, False)
            w.append(self._msg("user", U_RESUME.format(summary=summary_text)), False)
            for a_ids, o_ids in ep.steps[len(ep.steps) - k:] if k > 0 else []:
                w.append(a_ids, False)
                w.append(o_ids, False)
            if len(w.ids) <= cfg.C - cfg.T_comp or k == 0:
                return w
            k -= 1

    def _compact(self, eps: List[_Ep]):
        prompts = [ep.win.ids + self.qsum_ids + self.a_header for ep in eps]
        outs = self._generate(prompts, self.cfg.max_new_summary)
        for ep, out in zip(eps, outs):
            summary = self.tok.decode(out).strip()
            # record summarization segment in the closing window (optimized tokens)
            ep.win.append(self.qsum_ids, False)
            ep.win.append(self.a_header, False)
            ep.win.append(out, True)
            ep.win.append(self.a_footer, False)
            ep.summaries.append(summary)
            ep.n_comp += 1
            new_win = self._build_resume_window(ep, summary)
            ep.win = new_win
            ep.windows.append(new_win)

    # ------------------------------------------------------------- main loop
    def run(self, examples: List[dict]) -> List[Rollout]:
        cfg = self.cfg
        eps = [_Ep(ex, self.searcher, cfg.obs_word_floor, cfg.obs_max_docs) for ex in examples]
        for ep, ex in zip(eps, examples):
            ep.win.append(self.sys_ids, False)
            ep.win.append(self._msg("user", FIRST_USER.format(question=ex["question"])), False)

        while True:
            active = [ep for ep in eps if not ep.done]
            if not active:
                break
            # --- budget check / compaction (paper Eq. 7) ---
            need_comp = []
            for ep in active:
                if cfg.C - len(ep.win.ids) < cfg.T_comp:
                    if not cfg.compaction or ep.n_comp >= cfg.max_compactions:
                        ep.done = True
                        ep.stopped_budget = True
                    else:
                        need_comp.append(ep)
            if need_comp:
                self._compact(need_comp)
            active = [ep for ep in eps if not ep.done]
            if not active:
                break
            # --- one execution turn for every active episode ---
            prompts = [ep.win.ids + self.a_header for ep in active]
            outs = self._generate(prompts, self.cfg.max_new_turn)
            for ep, out in zip(active, outs):
                kept, text = self._truncate_at_tag(out)
                ep.win.append(self.a_header, False)
                ep.win.append(kept, True)
                ep.win.append(self.a_footer, False)
                a_chunk = self.a_header + kept + self.a_footer
                before = set(ep.env.retrieved)
                obs, done = ep.env.step(text)
                ep.n_turns += 1
                if self.shaping_bonus > 0 and obs is not None:
                    new_titles = {self.searcher.docs[i][0].strip().lower()
                                  for i in ep.env.retrieved - before}
                    hits = (new_titles & ep.sp_titles) - ep.sp_seen
                    if hits:
                        ep.sp_seen |= hits
                        ep.win.shaped += self.shaping_bonus * len(hits)
                if done:
                    ep.done = True
                    ep.answered = True
                elif obs is not None:
                    o_ids = self._msg("user", obs)
                    ep.win.append(o_ids, False)
                    ep.steps.append((a_chunk, o_ids))
                if ep.n_turns >= cfg.max_turns:
                    ep.done = True

        rollouts = []
        for ep in eps:
            f1, em = ep.env.reward()
            windows = [w for w in ep.windows if w.n_opt > 0]
            seg_shaped = [w.shaped for w in windows] if self.shaping_bonus > 0 else None
            rollouts.append(
                Rollout(
                    windows=windows,
                    seg_shaped=seg_shaped,
                    reward=f1,
                    f1=f1,
                    em=em,
                    answered=ep.answered,
                    stopped_budget=ep.stopped_budget,
                    n_compactions=ep.n_comp,
                    n_turns=ep.n_turns,
                    summaries=ep.summaries,
                    question=ep.env.question,
                    gold=ep.env.gold,
                    pred=ep.env.answer_text,
                )
            )
        return rollouts
