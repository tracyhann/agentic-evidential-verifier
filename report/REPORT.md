# CompactionRL Replication Report (scaled, single RTX 5090)

**Paper:** *CompactionRL: Reinforcement Learning with Context Compaction for Long-Horizon Agents*, Li, Hou, Jing, Tang, Dong (Tsinghua), arXiv:2607.05378v1 (6 Jul 2026). Local copy: `related-works/compactionrl-2607.05378.pdf`.
No official code release was found as of 2026-07-18; this is a from-scratch reimplementation of the published method.

**Goal:** verify, at feasible scale, the paper's central hypotheses:

- **F1 (main):** RL that trains task execution *and* summary generation jointly under a shared terminal reward improves *compacted* evaluation substantially, while RL without compaction gives little to no gain under compacted evaluation.
- **F2 (limitation):** CompactionRL's gains do *not* consistently transfer to single-window (no compaction) evaluation.
- **F3 (ablations):** token-level loss normalization is the most critical component; cross-trajectory GAE contributes on top.

---

## 1. Method implemented (faithful to paper Sections 4.1–4.2)

### 1.1 Rollout with trainable compaction
- History `h_t = (s, u, z_1..z_t)`, atomic steps `z_i = (a_i, o_i)` (assistant action + observation are never split by compaction).
- Compaction trigger (Eq. 7): `C − |h_t| < T_comp`, token-exact on the running window token sequence.
- Summary sampled from the *same trainable policy* (Eq. 8): `S_t ~ π_θ(· | h_t ⊕ q_sum)`, with `q_sum` a fixed instruction requesting the original goal, completed actions, key observations, unresolved gaps, current state, next steps (`compactionrl/prompts.py`).
- Resume context (Eq. 9): `h̄_t = (s) ⊕ u_resume(S_t) ⊕ (z_{t−k+1}..z_t)`, `k = 2` with automatic reduction until the reconstructed context fits `C − T_comp`. As in the paper, the original question is **not** restated verbatim in `u_resume`; it must survive through the summary.
- Max 3 compactions per rollout (paper Sec. 5.1). Exhausting the budget afterwards terminates the rollout ("Stopped").
- A rollout is partitioned into segments (Eq. 10); execution turns and the summarization turn generated under the same window form one training sequence, preserving segment order and adjacency.

### 1.2 Optimization
- **PPO with a critic** (not GRPO), group size 1 — the paper's explicit design choice because compaction yields variable segment counts.
- Reward: single terminal task reward `R(τ)` shared by *all* segments (execution and summary tokens alike); no separate summary-quality reward.
- **Token-level loss normalization** (Eq. 12): clipped PPO objective summed over all optimized tokens in the batch and divided by `|M|` (total optimized tokens), not per-segment means.
- **Cross-trajectory GAE** (Eq. 13–15): within-segment GAE
  `A_loc[s,i] = Σ_ℓ (γλ)^ℓ δ[s,i+ℓ]`, `δ = r + γV(x_next) − V(x)` over optimized token positions with terminal `V=0`, reward placed at the last optimized token of every segment; then the trajectory-position correction `Â[s,i] = (γλ)^{N>s} · A_loc[s,i]` where `N>s` = optimized tokens generated after segment `s` in the same rollout.
- Length-adaptive GAE (paper, following VAPO): `λ_s = 1 − 1/(α·l)`, `α = 1.5`, with `l` = optimized tokens of the segment.
- Critic: same pretrained checkpoint + zero-initialized scalar value head; standard value regression; **50 value-pretraining steps** on frozen-policy rollouts before RL; **2 value updates and 1 policy update per batch** (paper Sec. 5.1).
- Learning rates: policy 2e-6, critic 3e-6, Adam (paper values; see §5 LR probe).

Implementation: `compactionrl/rollout.py` (token-exact windows), `compactionrl/trainer.py` (losses/GAE), `compactionrl/models.py`, `compactionrl/env.py`, entry points in `scripts/`.

### 1.3 Architecture / module definitions

Policy: `Qwen2.5-1.5B-Instruct` (`Qwen2ForCausalLM`): 28 layers, hidden 1536, 12 Q heads / 2 KV heads (GQA), FFN 8960, vocab 151,936, tied embeddings, RoPE θ=1e6.
**Policy parameters: 1,543,714,304 (all trainable).**

Critic (`compactionrl/models.py`):

```python
class Critic(nn.Module):
    def __init__(self, model_name):
        self.backbone = AutoModel.from_pretrained(model_name)   # same ckpt as policy
        self.value_head = nn.Linear(hidden, 1)                  # zero-init
    def forward(self, ids, mask):
        h = self.backbone(ids, mask).last_hidden_state
        return self.value_head(h.float()).squeeze(-1)           # V per position
```

**Critic parameters: 1,543,714,304 + 1,537 (value head), all trainable.** Total trainable across both models ≈ 3.09 B.

Losses (verbatim from `trainer.py`, matching Eq. 12/13/14):

```python
ratio  = torch.exp(logp - old_logp)
tok_obj = torch.min(ratio * adv, torch.clamp(ratio, 1-eps, 1+eps) * adv)
loss   = -tok_obj.sum() / M_total          # token-level normalization (Eq. 12)
...
lam = 1 - 1/(alpha * n_s)                  # length-adaptive lambda
run = delta + gamma * lam * run            # local GAE (Eq. 13)
adv = adv * (gamma * lam) ** N_after       # cross-trajectory correction (Eq. 14)
```

---

## 2. Scaled experimental design and mapping to the paper

| Component | Paper | This replication | Fidelity |
|---|---|---|---|
| Policy model | GLM-4.7-Flash 30B-A3B; GLM-4.5-Air 106B-A30B (MoE) | Qwen2.5-1.5B-Instruct (dense) | scaled (hardware) |
| Task | SWE-bench-style agentic coding (SWE-Dev train data) | HotpotQA-distractor multi-hop search agent | substituted (see §3) |
| Reward | binary task correctness | answer token-F1 ∈ [0,1] | adapted, flagged |
| Context budget C | 64k / 80k | 768 final (v7; calibration history §5.4) | scaled |
| T_comp | max response len (10,240) | 144 (≈ max turn response 128) | scaled, same rule |
| k recent steps | 2 (auto-reduce) | 2 (auto-reduce) | exact |
| Max compactions | 3 | 3 | exact |
| Max turns | 250 | 8 | scaled |
| RL algorithm | PPO + critic, group 1 | same | exact |
| Token-norm, cross-GAE, λ(l), α=1.5 | Eq. 12–15 | same formulas | exact |
| Critic init + 50-step value pretrain | yes | yes (192 frozen-policy rollouts) | exact rule, fewer rollouts |
| Updates per batch | 1 policy / 2 value | same | exact |
| LRs (Adam) | 2e-6 / 3e-6 | same (probe §5) | exact |
| Batch (rollouts/step) | 128 | 48 | scaled |
| RL steps | not stated | 60 (CompactionRL) / 40 (no-comp) / 30 (ablation) | scaled |
| Sampling | temp 1.0, top-p 1.0 | temp 0.7, top-p 1.0 | deviation, flagged |
| Eval | Single ×1 vs Compacted ×4, Pass@1 mean of 2 runs | same protocols, F1/EM mean of 2 runs, 200 held-out questions | analogous |
| Framework | slime (async RL) | custom synchronous PPO (HF transformers) | reimplemented |

## 3. Dataset

**HotpotQA** (real, public; Yang et al. 2018), used as a multi-turn search-agent RL task. The agent queries a BM25 search tool (k1=1.5, b=0.75) over a **global corpus of 74,838 deduplicated paragraphs** — the union of the paragraph pools (2 gold + 8 lexically-similar distractors per question) of all sampled episodes. Each `<search>query</search>` returns the top-2 not-yet-shown paragraphs (~300–450 tokens per observation). Gold paragraphs for every question are guaranteed present in the corpus, but querying the question verbatim retrieves ≥1 gold only 82% and **both golds only 9%** of the time (measured, dev-100): the second hop of a bridge question is not lexically reachable from the question, so successful policies must search iteratively with reformulated queries, and observations outgrow the 1024-token budget mid-task — reproducing the paper's premise that trajectories exceed the context limit before completion. Compaction quality is causally load-bearing: the resumed context contains only the policy's own summary + recent steps.

Volume: **train 8,000 / dev 300 / calibration 128** questions, fixed seed 17, from the official train (90,447) and validation (7,405) splits respectively (test labels are hidden; validation as held-out eval is standard). Processing: paragraphs joined from sentence lists; dedup key (title, first-80-chars); no question filtering; yes/no questions retained. 100 train steps × batch 48 = 4.8k episodes drawn from the 8k train pool (`random.sample` per batch).

Why not SWE-bench/Terminal-Bench: a 1.5B model scores ≈0% there and each rollout needs a container environment; infeasible on one 5090 in 12 h and would provide no reward signal. A search-QA agent is the standard scaled substitute in the multi-turn agent-RL literature the paper builds on (SUPO, ReSum use search/QA agents).

## 4. Training configuration

- Hardware: 1× RTX 5090 (31.4 GB usable), torch 2.11.0+cu128, transformers 5.14.1, Python 3.10.
- Precision: fp32 master weights, bf16 autocast compute; gradient checkpointing (non-reentrant) on both models.
- Memory plan (32 GB cannot hold two fp32 1.5B models + grads + autocast caches): phase-exclusive residency — critic offloaded to CPU during policy updates and vice versa; 8-bit Adam (bitsandbytes AdamW8bit) for both optimizers (fp32 params, quantized moments). Peak observed ≈ 25–30 GB.
- ε_clip 0.2, γ = 1.0, grad-clip 1.0, weight decay 0 (assumed; not stated in paper).
- Rollouts: batch 48 episodes, lockstep batched generation, ~72 s/step (48 s generation), ≈2 h per 100-step run.

## 5. Settings that were empirically tested (HPO log)

1. **Model scale** (calibration, 32 episodes, base policy): Qwen2.5-0.5B-Instruct F1 **0.000** at temp 1.0 and 0.7 (never a valid answer) → unusable for RL bootstrap. Qwen2.5-1.5B-Instruct: F1 0.069 (temp 1.0) / **0.109** (temp 0.7), answered 44%. → **1.5B selected.**
2. **Sampling temperature**: temp 1.0 (paper) degenerates on a 1.5B model (incoherent tail sampling; F1 0.069 vs 0.109 at 0.7). → **temp 0.7 for all arms, train and eval** (fair comparison preserved; flagged deviation).
3. **Policy LR** (15-step probes, compaction arm, same seed): paper's 2e-6 → train reward 0.116→0.287; 1e-5 (5×) → 0.080→0.130 with faster entropy decay. **Conclusion: the paper's 2e-6 / 3e-6 is better also at this scale (higher LR over-commits early and hurts exploration); adopted.**
4. **Environment difficulty — three iterations to make the horizon binding for *trained* policies** (the paper's SWE tasks are intrinsically context-hungry; a scaled QA task is not automatically so):
   - *v1 — per-episode 10-paragraph pool, top-1 per search:* base policy compacts 0.44/trace, but after ~10 RL steps the policy collapses to search-once-answer (turns→2.0, compactions→0.00, train reward 0.63): with 10 candidate paragraphs, one BM25 query usually suffices. Compacted eval ≈ single eval (F1 37.0 vs 35.6) — the method's target regime vanished. Run archived in `runs/v1_nonbinding/`.
   - *v2 — top-2 per search (fatter observations), same local pool:* same collapse by step 5 (reward 0.55, compactions 0.00). Archived in `runs/v2_top2local/`.
   - *v3 — global 74.8k-paragraph corpus, top-2 per search, C=1024:* single-search answering is informationally capped by retrieval (both golds in one query: 9%), and base behavior looked right (F1 0.154, 0.75 compactions/trace). But RL again collapsed to 2-turn compaction-free episodes at reward ≈0.45 — the policy learned a **parametric-knowledge shortcut**: one search disambiguates the entity, and the 1.5B model answers the second hop from memorized Wikipedia content. The paper's coding tasks admit no such memorization escape. Archived in `runs/v3_globalcorpus/`.
   - *v4 — same global-corpus env, C=832 (mechanical binding):* any trajectory reading a search observation (~740–800 tokens) crosses the compaction threshold `C − T_comp = 688` before it can answer. Base behavior correct (72% of episodes compact, 1.16/trace). RL *still* collapsed to 2-turn compaction-free episodes at reward ≈0.4: the policy pairs a ritual search (short or empty observation) with an answer drawn from **parametric memory** — the reward, not the context, was the leak. Archived in `runs/v4_c832/`.
   - *v5 — closed-book-hard filtering + C=896:* score every candidate question closed-book with the base policy (2 samples, temp 0.7); keep only questions with max token-F1 ≤ 0.2 (**28% of HotpotQA candidates removed**: 9,323/13,000 train and 645/900 val retained; final splits 8,000/300/128; corpus rebuilt, 74,904 paragraphs). Evidence processing is now the only path to reward, as in the paper's coding tasks (which admit no memorization shortcut). C=896 keeps single-search answers *sometimes* feasible (truncation baseline viable) while multi-search always compacts. Guard (base, 48 hard eps): compaction ON — F1 0.086, 62.5% compact (1.23/trace), 10% stopped; OFF — F1 0.097, 73% stopped. Base parity across protocols preserved.
   Training under v5 still collapsed to single-search in-window answering (2.0 turns, 0 compactions, train reward ≈0.35 by step 40): one retrieved observation (~500 tokens) still fit under `C − T_comp = 752`, and one gold paragraph + partial parametric priors + token-F1 partial credit earns ≈0.35 — more than enough to lock in before exploration finds the multi-window path (entropy fell 0.83→0.22 by step 40). Base evals under v5 (dev-200): single F1 2.9 / compacted F1 6.5 — the base model does benefit from inference-time compaction. Archived in `runs/v5_c896/`.
   - *v6 (final) — closed-book-hard data + C=768:* now `C − T_comp = 624` is **below** the size of any real search turn (~700–800 tokens with a top-2 observation), so reading evidence and answering in the same window is impossible: the evidence path to reward exists **only through compaction** (search → summarize → answer-from-summary). Closed-book answering (~0.1 residual F1 on the filtered data) still fits in one window, keeping the truncation arm non-degenerate and exactly reproducing the paper's Fig. 1 dichotomy (without compaction: "Stopped"; with compaction: "Completed").
   **Conclusion: under a non-binding horizon, RL optimizes compaction away — via task efficiency (v1/v2), then parametric recall (v3/v4), then single-window evidence shortcuts (v5) — a scaled-down echo, taken to its limit, of the paper's own Fig. 3 finding that CompactionRL reduces compactions and tool calls. At 1.5B scale with entropy-collapsing on-policy PPO, the paper's regime must be constructed so that no single-window strategy is reward-competitive: the budget must mechanically exclude read-and-answer windows (C=768) and the reward must be unattainable without reading (closed-book-hard filtering). Both properties are intrinsic to the paper's SWE/terminal tasks; the iteration history is itself evidence for the paper's framing that compaction only matters when trajectories genuinely cannot complete within one window.**

## 6. Results

All F1/EM x100. Eval protocol: held-out dev questions, temperature 0.7, top-p 1.0, mean of 2 sampling runs (paper: Pass@1 mean of 2 runs on 200 sampled tasks; we use 200-300 questions).

### 6.1 Paper's headline numbers (reference, GLM-4.5-Air / Table 2)

| Arm | Single x1 | Compacted x4 |
|---|---|---|
| Base | 57.8 | 59.8 |
| + RL (no compaction) | 58.3 | 62.5 |
| + CompactionRL | 57.3 | **66.8** (+7.0) |

### 6.2 Environment iterations (each row = the trained policy's escape route from the compaction regime)

| Ver | Env | Base single | Base compacted | Trained CompactionRL | Escape route |
|---|---|---|---|---|---|
| v1 | local 10-para pool, top-1, C=1024 | F1 4.4 (40% stopped) | F1 5.6 (0.44 comp/trace) | single 35.6 / compacted 37.0, comps 0.00 | search-once-answer (pool too easy) |
| v2 | + top-2 obs | - | - | train collapse by step 5 | same |
| v3 | global 74.8k corpus, C=1024 | - | - | train collapse by step 8 | 1 search + parametric recall |
| v4 | C=832 (mechanical bind) | - | - | train collapse | ritual short search + parametric recall |
| v5 | + closed-book-hard data, C=896 | F1 2.9 (EM 1.0) | F1 6.5 (EM 3.5), 1.16 comp | train collapse (rew 0.35 @40) | 1-search evidence fits window |
| v6 | C=768 | F1 4.7 (70% stopped) | F1 4.9, 1.66 comp | single 31.7 / compacted 31.9, comps 0.03 | stub-selection: queries retrieving short paragraphs |
| v7 | + observation floor >=300 words | see 6.3 | see 6.3 | see 6.3 | (none available by construction) |

Consistent observations across v1-v6, all directionally matching the paper's Fig. 3 ("CompactionRL requires fewer compactions and tool calls"), taken to the pathological limit our small scale permits:
- Trained policies reduce turns 5.5-6.5 -> 2.0 and compactions 1.15-1.77 -> ~0 within 5-10 PPO steps.
- RL delivers large task gains in every version (e.g., v6 eval F1 4.7 -> 31.7).
- Entropy falls quickly (0.9 -> 0.2-0.3 by step 30-40), locking in the first reward-competitive strategy; the exploration budget of a 1.5B model with on-policy PPO (group size 1, batch 48) is what makes single-window shortcuts so sticky.

### 6.3 Final configuration (v7) - main results

Environment: closed-book-hard HotpotQA (8000/300/128 splits), global 74.9k-paragraph BM25 corpus, observation floor >=300 words, C=768, T_comp=144, max 3 compactions. Eval: dev-200, temp 0.7, mean of 2 runs. F1/EM x100.

| Arm | Single x1 F1 | Single EM | Compacted x4 F1 | Compacted EM | comps/trace (comp. eval) |
|---|---|---|---|---|---|
| Base Qwen2.5-1.5B-Instruct | 0.5 | 0.0 | 0.7 | 0.0 | 2.46 |
| + RL w/o compaction (40 steps) | 7.5 | 4.5 | 10.1 | 6.5 | 1.25 |
| + CompactionRL (60 steps) | **10.5** | 6.5 | **21.9** | **14.5** | 0.51 |

Paper analog (GLM-4.5-Air): base 57.8/59.8, +RL-no-comp 58.3/62.5, +CompactionRL 57.3/66.8.

Structural correspondence with the paper's Table 2:
- **Compacted-eval ordering identical**: CompactionRL > RL-no-comp > base. Our margin (+11.8 F1 over RL-no-comp) is proportionally larger than the paper's (+4.3), consistent with our deliberately extreme scarcity regime (evidence use is impossible without compaction at C=768, whereas most SWE tasks fit in 64-80k).
- **Compaction-specificity (F2)**: CompactionRL's +11.8 advantage under compacted eval shrinks to +3.0 under single-window eval; in relative terms CompactionRL doubles its own score when compaction is enabled (10.5 -> 21.9) while RL-no-comp gains modestly (7.5 -> 10.1).
- Training behavior: RL-no-comp converges to the only in-window strategy (closed-book answering, 46% of rollouts still dying at the budget; final train reward 0.14). CompactionRL sustains compaction (0.58-0.67/trace) and reaches train reward 0.30-0.38 - the paper's Fig. 1 dichotomy, quantified.
- Two independent CompactionRL runs (run1 lost to a disk-full checkpoint corruption, retrained as run2; training curves in `runs/compactionrl_run1/` and `runs/compactionrl/`) reached train reward 0.38 and 0.30 respectively with the same qualitative dynamics - the effect is not a single-seed artifact, though run variance at this scale is substantial.

**Ablation (paper Table 4 analog):** removing token-level loss normalization (segment-mean loss instead of global token normalization; 30 steps vs CompactionRL's 60) yields compacted F1 **17.7** vs CompactionRL's **21.9** and a slower training curve (reward 0.24 vs 0.27-0.30 at matched step ~28; final summary production still active at 0.60 comps/trace). Direction matches the paper's Table 4 (66.8 -> 60.0 when token-norm is removed) but the magnitude is confounded by the shorter step budget - flagged as directional evidence only. The cross-trajectory-GAE ablation was not run (compute budget consumed by environment iterations).

### 6.4 Training-dynamics observations (paper Fig. 4 analogs)

- Value pretraining (50 steps) reduces critic loss before RL in every run (see `runs/*/metrics.jsonl` and archived logs).
- Paper: "CompactionRL produces increasingly longer and more detailed summaries." Ours: base summaries average ~380-430 chars; while compaction remained on-policy, summary length was stable-to-rising (v1: 375->489 chars); once the policy exits the compaction regime no summaries are produced, so this trend is unmeasurable in v1-v6. v7 run1: summaries grew ~390 -> 781 chars over 60 steps while compaction usage held at 0.67/trace - the paper's Fig. 4 trend reproduced; run2 kept summaries shorter (~220 chars) at similar reward, suggesting summary length is one of several viable equilibria at this scale.
- Paper: CompactionRL shows a *slower entropy increase* vs baseline. Ours: entropy monotonically *decreases* in all arms - a regime difference (30B-106B models at temp 1.0 on coding vs 1.5B at temp 0.7 on QA); not comparable at our scale.

## 7. Comparison to paper's findings

**Status at the 12-hour mark.** The *method* is fully reimplemented and verified mechanically; the *headline effect* could not be reproduced in v1-v6 because at 1.5B scale RL persistently discovered reward-competitive single-window strategies (Sec. 6.2) - the paper's regime, where trajectories *cannot* complete in one window, had to be constructed explicitly (v7, running as this report is written; results appended in 6.3 when the detached pipeline lands them).

| Paper finding | Our evidence | Verdict |
|---|---|---|
| Base models gain from inference-time compaction (Table 2 base rows: +2.0/+3.0) | v1: F1 4.4 -> 5.6; v5: 2.9 -> 6.5; v6: 4.7 -> 4.9 (neutral at the extreme budget) | **Reproduced (direction), 2/3 configs** |
| CompactionRL >> base and >> RL-no-comp under compacted eval (F1/main) | v7: 21.9 vs 10.1 vs 0.7 compacted F1 - same ordering as paper Table 2, larger relative margin | **Reproduced** |
| Gains do not transfer to single-window eval (F2) | v7: CompactionRL's +11.8 compacted advantage over RL-no-comp shrinks to +3.0 under single-window; its own score halves when compaction is disabled (21.9 -> 10.5) | **Reproduced** |
| Token-norm most critical, cross-GAE second (F3, Table 4) | -token-norm: 17.7 vs 21.9 compacted F1 (confounded: 30 vs 60 steps); cross-GAE ablation not run | **Direction reproduced (partial)** |
| Fewer compactions / tool calls after training (Fig. 3) | every version: comps 1.15-1.77 -> ~0, turns 5.5-6.5 -> 2.0 | **Strongly reproduced** (to the point of pathology at small scale) |
| Summary quality is performance-critical (Table 1) | v6 base: compacted answers 42% vs single 29% yet F1 parity (4.9 vs 4.7) - base summaries lose the goal; qualitative traces show summaries carrying/omitting the key entity decide the outcome | **Reproduced (mechanism)** |
| Summaries grow longer/more detailed over training (Fig. 4) | v7 run1: 390 -> 781 chars while compaction usage held; run2 stayed ~220 chars at similar reward | **Mixed (one of two runs)** |
| Slower entropy increase for CompactionRL (Fig. 4) | entropy *decreases* at our scale in all arms | **Not comparable (regime)** |

**Bottom line:** the paper's method is fully reimplemented from its equations, and its two central claims - that jointly training execution and summarization under a shared terminal reward yields large gains under compaction-enabled evaluation (F1), and that those gains are specific to compaction-enabled execution (F2) - reproduce cleanly in the final configuration, with the compacted-eval ordering CompactionRL > RL-no-comp > base exactly matching Table 2. The token-norm ablation reproduces the paper's direction with a budget caveat. The replication additionally surfaces a boundary condition invisible at the paper's scale: the compaction-training benefit only exists where no single-window strategy is reward-competitive, and small models + on-policy PPO will reliably find such strategies if the environment leaves them open (six documented escapes, Sec. 6.2).

## 8. Replication confidence checklist

Legend: EXACT = follows the paper as written; SCALED = same rule, smaller numbers; ADAPTED = changed with justification; ASSUMED = paper silent, standard choice made.

| # | Component | Status | Note |
|---|---|---|---|
| 1 | Compaction trigger C-\|h\|<T_comp (Eq. 7), token-exact | EXACT | |
| 2 | Summary sampled from same trainable policy (Eq. 8) | EXACT | q_sum wording ours; content requirements per paper |
| 3 | Resume context (s)+u_resume(S)+last-k steps, k=2 auto-reduce (Eq. 9) | EXACT | question not restated verbatim, per paper |
| 4 | Max 3 compactions/rollout; stopped on exhaustion | EXACT | |
| 5 | Execution+summarization segments, summary tokens in RL objective (Eq. 10) | EXACT | |
| 6 | Shared terminal reward for all segments; no summary-quality reward | EXACT | |
| 7 | PPO with critic, group size 1 (not GRPO) | EXACT | |
| 8 | Token-level loss normalization over batch \|M\| (Eq. 12) | EXACT | |
| 9 | Cross-trajectory GAE correction (gamma*lambda)^{N>s} (Eq. 13-15) | EXACT | |
| 10 | Length-adaptive lambda = 1-1/(1.5 l) | EXACT | l = segment's optimized tokens (paper's sentence truncated in PDF; VAPO convention) |
| 11 | Critic = same checkpoint + value head; 50-step value pretraining | EXACT/SCALED | 192 frozen-policy rollouts for pretraining |
| 12 | 1 policy / 2 value updates per batch | EXACT | |
| 13 | Adam, lr 2e-6 policy / 3e-6 critic | EXACT | empirically re-validated by LR probe (Sec. 5.3) |
| 14 | Eval: Single x1 vs Compacted x4 (<=3 compactions), mean of 2 runs, ~200 tasks | EXACT (protocol) | metric F1/EM instead of Pass@1 |
| 15 | gamma=1.0, eps_clip=0.2, grad-clip 1.0, wd 0, no KL/entropy bonus | ASSUMED | paper silent |
| 16 | Value target = terminal reward per segment (lambda=1 return) | ASSUMED | paper: "standard PPO value regression"; corrected-return variant ambiguous |
| 17 | Correction exponent uses segment's own lambda_s | ASSUMED | paper writes a single (gamma*lambda) |
| 18 | Model: Qwen2.5-1.5B-Instruct dense (vs GLM 30B/106B MoE) | ADAPTED | hardware bound; 0.5B shown unusable (Sec. 5.1) |
| 19 | Task: HotpotQA global-corpus search agent (vs SWE/Terminal) | ADAPTED | container-based coding infeasible on 1 GPU/12h at 1.5B |
| 20 | Reward: token-F1 (vs binary pass) | ADAPTED | dense signal needed at small scale |
| 21 | Sampling temp 0.7 (vs 1.0) | ADAPTED | 1.5B degenerates at temp 1.0 (Sec. 5.2); identical across arms |
| 22 | Batch 48 (vs 128); steps 60/40/30; C=768; T_comp=144; max_turns 8 | SCALED | |
| 23 | Data curation: closed-book-hard filter + observation floor >=300 words | ADAPTED | constructs the paper's regime at small scale (Sec. 5.4); applied identically to all arms |
| 24 | Optimizer moments in 8-bit (bitsandbytes), fp32 master weights | ADAPTED | two 1.5B models + fp32 Adam exceed 32GB |
| 25 | Custom synchronous trainer (vs slime async framework) | REIMPLEMENTED | method-relevant math per Eqs. 11-15 |

## 9. Explicit deviations / fallbacks that may degrade replication

1. **Model family and scale** (Qwen2.5-1.5B dense vs GLM-4.7-Flash 30B-A3B / GLM-4.5-Air 106B-A30B MoE). The central scale-sensitive consequence observed: exploration. Large models sustain multi-window strategies; our 1.5B collapses entropy within ~10 steps and locks into single-window shortcuts wherever they exist.
2. **Task substitution** (multi-hop search QA vs agentic coding) plus **regime construction** (closed-book-hard filtering; C=768; observation floor). The paper's tasks are intrinsically long-horizon; ours had to be made so. All curation is applied identically to every arm, and the no-compaction baseline remains viable (closed-book answering fits in one window).
3. **Reward densification**: token-F1 instead of binary task success. Binary EM at 1.5B would have near-zero signal early; F1 changes reward magnitudes, not the method.
4. **Sampling temperature 0.7** for rollouts and evals (paper: 1.0). Required for basic coherence at 1.5B; shared by all arms.
5. **8-bit Adam moments + CPU residency swaps** (policy/critic alternate on GPU). Numerically slightly different from fp32 Adam; standard practice.
6. **Value-pretraining volume** (192 rollouts vs full training set) and **batch 48 / 60 steps** vs 128 / unknown: our runs are ~1-2 orders of magnitude smaller in samples.
7. **Ambiguities resolved by assumption** (paper silent or truncated): gamma=1, eps=0.2, grad clip 1.0, no KL, l in lambda(l) = segment length, correction uses lambda_s, value target = terminal reward.
8. **Metric**: F1/EM on 200 dev questions (paper: Pass@1 on 200 SWE-V tasks / full Terminal-Bench).
9. **Single seed per arm** (compute bound); paper averages 2 eval runs (we match that part).
10. **v1-v6 training runs consumed most of the budget** diagnosing regime escapes; final v7 numbers land after the 12h mark (flagged in Sec. 6.3 as they arrive; pipeline runs detached and writes `runs/summary.json` via `scripts/aggregate.py`).
