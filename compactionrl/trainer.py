"""CompactionRL PPO trainer (paper Sec. 4.2).

- PPO with a critic, group size 1 (no group-relative baseline).
- Token-level loss normalization over all optimized tokens |M| in the batch (Eq. 12);
  ablation: segment-level averaging.
- Cross-trajectory GAE: local GAE within each segment (Eq. 13) with length-adaptive
  lambda_s = 1 - 1/(alpha * n_s), then trajectory-position correction
  A_hat = (gamma*lambda_s)^{N_>s} * A_loc (Eq. 14); ablation: no correction.
- Terminal task reward placed at the last optimized token of every segment;
  value targets are the terminal reward (gamma = 1, only terminal rewards).
- 1 policy gradient step and 2 critic steps per batch (paper Sec. 5.1).
"""

import math
from dataclasses import dataclass
from typing import List

import torch

from .models import policy_logprobs_and_entropy


@dataclass
class Sample:
    """One context-window training sequence (a compaction segment group)."""
    ids: torch.Tensor        # [L] token ids of the full window
    opt_pos: torch.Tensor    # [n] positions (indices into ids) of optimized tokens
    reward: float            # rollout-level terminal reward R(tau)
    n_after: int             # N_>s: optimized tokens generated after this window
    # filled during train_step:
    old_logp: torch.Tensor = None
    adv: torch.Tensor = None
    vtarget: torch.Tensor = None


def rollouts_to_samples(rollouts) -> List[Sample]:
    samples = []
    for r in rollouts:
        n_opts = [w.n_opt for w in r.windows]
        for i, w in enumerate(r.windows):
            ids = torch.tensor(w.ids, dtype=torch.long)
            opt_pos = torch.tensor(
                [j for j, o in enumerate(w.opt) if o and j > 0], dtype=torch.long
            )
            # paper: shared terminal reward on every segment; step-wise arms add
            # a per-segment shaping bonus on top (seg_shaped)
            rew = r.reward
            if r.seg_shaped is not None:
                rew = rew + r.seg_shaped[i]
            samples.append(
                Sample(ids=ids, opt_pos=opt_pos, reward=rew,
                       n_after=int(sum(n_opts[i + 1:])))
            )
    return samples


class PPOTrainer:
    def __init__(self, policy, critic, cfg, device="cuda"):
        self.policy = policy
        self.critic = critic
        self.cfg = cfg
        self.device = device
        # 8-bit Adam states: two 1.5B models with fp32 Adam states would need ~48GB.
        # fp32 master weights are kept; only optimizer moments are quantized.
        import bitsandbytes as bnb
        opt_cls = bnb.optim.PagedAdamW8bit if getattr(cfg, "paged_optim", False) else bnb.optim.AdamW8bit
        p_params = [p for p in policy.parameters() if p.requires_grad]
        c_params = [p for p in critic.parameters() if p.requires_grad]
        self.opt_policy = opt_cls(p_params, lr=cfg.lr, weight_decay=0.0)
        self.opt_critic = opt_cls(c_params, lr=cfg.critic_lr, weight_decay=0.0)
        # activation memory for 1.5B backward does not fit in 32GB otherwise
        policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        critic.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # ---------------------------------------------------------------- helpers
    def _microbatches(self, samples: List[Sample]):
        # pack length-sorted sequences under a token budget to bound activation memory
        order = sorted(range(len(samples)), key=lambda i: len(samples[i].ids))
        budget = self.cfg.mb_tokens
        cur, cur_tok = [], 0
        for i in order:
            L = len(samples[i].ids)
            if cur and (len(cur) + 1) * max(cur_tok, L) > budget:
                yield cur
                cur, cur_tok = [], 0
            cur.append(samples[i])
            cur_tok = max(cur_tok, L)
        if cur:
            yield cur

    def _pad(self, batch: List[Sample]):
        L = max(len(s.ids) for s in batch)
        ids = torch.zeros(len(batch), L, dtype=torch.long)
        attn = torch.zeros(len(batch), L, dtype=torch.long)
        rows, tgts = [], []
        for b, s in enumerate(batch):
            ids[b, : len(s.ids)] = s.ids
            attn[b, : len(s.ids)] = 1
            for p in s.opt_pos.tolist():
                rows.append((b, p - 1))
                tgts.append(s.ids[p].item())
        return (
            ids.to(self.device),
            attn.to(self.device),
            torch.tensor(rows, dtype=torch.long, device=self.device),
            torch.tensor(tgts, dtype=torch.long, device=self.device),
        )

    @torch.no_grad()
    def _compute_old_and_adv(self, samples: List[Sample]):
        """Old log-probs, values, local GAE + cross-trajectory correction, value targets.

        Two single-resident passes: at 4B scale policy+critic cannot both sit on
        the GPU (2 x 16GB fp32), so pass A (policy) computes old log-probs, then
        residency swaps and pass B (critic) computes values + GAE.
        """
        cfg = self.cfg
        # ---- pass A: old log-probs (policy resident, critic on CPU) ----
        self.critic.to("cpu")
        self.policy.to(self.device)
        torch.cuda.empty_cache()
        for batch in self._microbatches(samples):
            ids, attn, rows, tgts = self._pad(batch)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logp, _ = policy_logprobs_and_entropy(self.policy, ids, attn, rows, tgts)
            off = 0
            for s in batch:
                n = len(s.opt_pos)
                s.old_logp = logp[off: off + n].float().cpu()
                off += n
        # ---- pass B: values + GAE (critic resident, policy on CPU) ----
        self.policy.to("cpu")
        self.critic.to(self.device)
        torch.cuda.empty_cache()
        for batch in self._microbatches(samples):
            ids, attn, rows, tgts = self._pad(batch)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                values = self.critic(ids, attn)  # [B, L]
            for b, s in enumerate(batch):
                n = len(s.opt_pos)
                pos = s.opt_pos.tolist()
                v = values[b].float().cpu()
                # V(x_{s,i}) = value at position just before optimized token i
                V = [v[p - 1].item() for p in pos] + [0.0]  # terminal bootstrap = 0
                lam = max(0.0, 1.0 - 1.0 / (cfg.alpha * max(1, n)))
                gamma = cfg.gamma
                rew = [0.0] * n
                if n > 0:
                    rew[-1] = s.reward
                adv = [0.0] * n
                run = 0.0
                for i in reversed(range(n)):
                    delta = rew[i] + gamma * V[i + 1] - V[i]
                    run = delta + gamma * lam * run
                    adv[i] = run
                a = torch.tensor(adv, dtype=torch.float32)
                if cfg.cross_gae and s.n_after > 0:
                    a = a * (gamma * lam) ** s.n_after   # Eq. 14
                s.adv = a
                s.vtarget = torch.full((n,), s.reward, dtype=torch.float32)

    # ---------------------------------------------------------------- updates
    def _policy_update(self, samples: List[Sample]):
        self.policy.train()
        cfg = self.cfg
        self.critic.to("cpu")
        self.policy.to(self.device)
        torch.cuda.empty_cache()
        M_total = sum(len(s.opt_pos) for s in samples)
        n_seg = len(samples)
        self.opt_policy.zero_grad(set_to_none=True)
        stats = {"entropy": 0.0, "ratio_dev": 0.0, "clipfrac": 0.0}
        for batch in self._microbatches(samples):
            ids, attn, rows, tgts = self._pad(batch)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logp, ent = policy_logprobs_and_entropy(self.policy, ids, attn, rows, tgts)
            old = torch.cat([s.old_logp for s in batch]).to(self.device)
            adv = torch.cat([s.adv for s in batch]).to(self.device)
            ratio = torch.exp(logp.float() - old)
            un = ratio * adv
            cl = torch.clamp(ratio, 1 - cfg.eps_clip, 1 + cfg.eps_clip) * adv
            tok_obj = torch.min(un, cl)
            if cfg.token_norm:
                loss = -tok_obj.sum() / M_total                     # Eq. 12
            else:  # ablation: segment-level averaging
                loss, off = 0.0, 0
                for s in batch:
                    n = len(s.opt_pos)
                    loss = loss + (-tok_obj[off: off + n].mean()) / n_seg
                    off += n
            # entropy bonus: prevents policy collapse to a degenerate (e.g. answer-early)
            # near-deterministic policy (Report-4 Sec.10 collapsed at entropy 0.069)
            if getattr(cfg, "ent_coef", 0.0) > 0:
                loss = loss - cfg.ent_coef * ent.float().sum() / M_total
            loss.backward()
            with torch.no_grad():
                w = len(logp) / max(1, M_total)
                stats["entropy"] += ent.float().mean().item() * w
                stats["ratio_dev"] += (ratio - 1).abs().mean().item() * w
                stats["clipfrac"] += ((ratio - 1).abs() > cfg.eps_clip).float().mean().item() * w
        gn = torch.nn.utils.clip_grad_norm_(self.policy.parameters(), cfg.grad_clip)
        self.opt_policy.step()
        stats["policy_grad_norm"] = float(gn)
        return stats

    def _critic_update(self, samples: List[Sample]):
        self.critic.train()
        cfg = self.cfg
        # only the critic lives on GPU during its update (32GB does not hold two
        # fp32 1.5B models + grads + autocast weight caches)
        self.policy.to("cpu")
        self.critic.to(self.device)
        torch.cuda.empty_cache()
        M_total = sum(len(s.opt_pos) for s in samples)
        losses = []
        for _ in range(cfg.value_epochs):
            self.opt_critic.zero_grad(set_to_none=True)
            tot = 0.0
            for batch in self._microbatches(samples):
                ids, attn, _, _ = self._pad(batch)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    values = self.critic(ids, attn)
                vs, ts = [], []
                for b, s in enumerate(batch):
                    pos = torch.tensor([p - 1 for p in s.opt_pos.tolist()], dtype=torch.long)
                    vs.append(values[b][pos.to(self.device)])
                    ts.append(s.vtarget.to(self.device))
                v = torch.cat(vs).float()
                t = torch.cat(ts)
                loss = ((v - t) ** 2).sum() / M_total
                loss.backward()
                tot += loss.item()
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), cfg.grad_clip)
            self.opt_critic.step()
            losses.append(tot)
        return {"value_loss": losses[-1]}

    # ---------------------------------------------------------------- API
    def train_step(self, rollouts):
        samples = rollouts_to_samples(rollouts)
        samples = [s for s in samples if len(s.opt_pos) > 0]
        if not samples:
            return {}
        torch.cuda.empty_cache()
        self._compute_old_and_adv(samples)
        vstats = self._critic_update(samples)
        self.opt_critic.zero_grad(set_to_none=True)
        pstats = self._policy_update(samples)
        self.opt_policy.zero_grad(set_to_none=True)
        # restore policy residency for the next rollout phase
        self.policy.to(self.device)
        adv_all = torch.cat([s.adv for s in samples])
        return {
            **pstats, **vstats,
            "n_segments": len(samples),
            "n_opt_tokens": int(sum(len(s.opt_pos) for s in samples)),
            "adv_mean": adv_all.mean().item(),
            "adv_std": adv_all.std().item(),
        }

    def value_pretrain_step(self, samples):
        # critic-only regression steps on frozen-policy rollouts (paper: 50 steps)
        with torch.no_grad():
            for s in samples:
                if s.vtarget is None:
                    s.vtarget = torch.full((len(s.opt_pos),), s.reward, dtype=torch.float32)
        return self._critic_update(samples)
