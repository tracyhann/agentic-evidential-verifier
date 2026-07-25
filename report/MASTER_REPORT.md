# Evidential Gated Belief-State Memory for Long-Horizon Agents
## Master Report — Architecture, Experiments, Findings, and Next Steps

**Backbone:** Qwen3-4B (identical across every arm). **Hardware:** single RTX 5090 (32 GB).
**Task:** multi-hop retrieval QA (HotpotQA distractor) in multi-question **sessions** (k questions
share one persistent agent state). **Status:** experimental arc complete; no runs in flight.

---

## 0. Executive summary

We built an **Evidential Deep Learning (EDL) gated belief-state** memory for long-horizon agents and
compared it head-to-head against **CompactionRL** (RL-trained free-form summary compaction) on the
same 4B backbone. The motivating claim was that an *uncertainty-gated* update to a *bounded, structured*
state would resist contamination and stay lean where free-form summarization drifts and grows.

**What we found, honestly:**
- **Clean accuracy: parity, not a win.** The best belief version ties a fairly-configured CompactionRL
  (F1 23.9 vs 23.4, n.s.). Four independent attempts to break the tie all failed — the gap is a
  **synthesis deficit** (per-answer quality cond-F1 ~24 vs 35) that appears to be an architectural
  ceiling of an atomic-claim representation.
- **Poison robustness: a real, significant win.** On a poisoned corpus, our method adopts the planted
  lie at **half the rate** of CompactionRL on like-for-like committed answers (10.7% vs 19.4%,
  paired −8.7 SIG). This is the core motivation, validated.
- **Efficiency: a structural win.** Bounded context (~590 tok, flat across the horizon) vs CompactionRL's
  growing summary; zero summarization compute; full answer coverage.

**Defensible contribution:** *bounded, poison-robust agent memory at parity accuracy and lower cost* —
an efficiency + robustness result, not an accuracy improvement, with a well-delimited negative result
(four attempts) showing the accuracy ceiling is architectural.

---

## 1. Model architecture

### 1.1 Motivation

Long-horizon agents fail partly because their internal state update is **indiscriminate and ungated**:
every observation is folded into context (or a summary), so noise, distractors, and adversarial content
accumulate and contaminate later reasoning, while the context grows unboundedly. We replace the free-form
running summary with an **evidential update controller** that models uncertainty over each candidate
state edit and admits only well-supported atomic claims into a **bounded, structured belief state**.

### 1.2 Components

**(a) Atomizer.** Rule-based extraction of atomic claims from a retrieved observation. Each claim is
title-prefixed for grounding (e.g. `[Goats Head Soup] released in August 1973`).
- `v1` (fixed): sentence split, hard-truncate at 40 words. *Bug found:* truncation silently drops
  answer-bearing clauses on long sentences.
- `v2` (soft): clause-split long sentences into self-contained sub-claims (no truncation). Strictly better.

**(b) EDL cascade — three frozen pretrained heads** (Dirichlet evidence: α = softplus(logits)+1,
uncertainty U = K/Σα, admission prob p_admit = α_admit/Σα). These are the "evidential update controller":
- **Admission** `(question, claim) → (admit, uncertain, p_admit)`: is this claim well-supported enough
  to enter state?
- **Merge** `(claim, belief) → merge?`: does this claim corroborate an existing belief (↑ its mass)?
- **Relation** `(claim, belief) → supports / contradicts / none`: structural links + conflict tags.
- Low-evidence-but-plausible claims go to a **quarantine** buffer (recoverable if later corroborated),
  not into the acting context.

**(c) Belief state.** A bounded list of `Belief(text, mass, turn, supports[], conflicts[])`:
- `mass` = corroboration count (independent supporting turns), `turn` = recency.
- **Bounded (fixed) variant:** MAX_BELIEFS=12, per-claim cap 40 words. Eviction key
  `(has_conflicts, mass, turn)` — conflicted/low-mass/old evicted first.
- **Soft/dynamic variant (better):** single **total token budget** (~380 words/500 tokens),
  **value-per-token eviction**, non-truncating claims. Number of beliefs floats with the budget.
- Serialized into the acting window each turn with corroboration/conflict tags.

**(d) Acting loop.** Each turn the acting window is rebuilt from scratch: `system + serialized beliefs +
last action`. The RL policy emits exactly one action: `<search>query</search>` or `<answer>text</answer>`.
Raw observations **never** enter the acting window — they are atomized, gated, and discarded. Context
budget C=768, compaction threshold T_comp=144, so the acting window is bounded at C−T_comp=624 tokens;
if the serialized state exceeds it, beliefs are evicted until it fits.

**(e) Training.** PPO with the CompactionRL recipe: token-level loss normalization (Eq. 12),
cross-trajectory length-adaptive GAE (Eqs. 13–15), terminal F1 reward. **4B-on-32GB recipe:** freeze
embeddings + bottom 10/36 layers (bf16), PagedAdamW8bit, two-pass residency swap (policy and critic never
co-resident during the update), the frozen EDL heads offloaded to CPU during the PPO update. 60 PPO steps,
batch 48. The EDL heads are **frozen** — RL trains only the acting policy.

### 1.3 What is and isn't trained
- **Trained:** the acting policy (query formulation, when-to-answer, answer extraction).
- **Frozen:** the EDL cascade (the novel "controller"), the atomizer (rule-based), the eviction policy
  (hand-written heuristic). *Consequence:* RL improves how the agent acts against the gated state, not
  the gate itself.

### 1.4 Baseline — CompactionRL
RL-trained free-form summary compaction (arXiv 2607.05378) on the identical backbone. When context nears
the budget it emits a learned **summary** and rebuilds the window from it + k-recent steps. Same C, T_comp,
turn caps, data, and retriever as the belief arm.

---

## 2. Experimental setup

- **Task / horizon:** HotpotQA-distractor multi-hop QA; long-horizon regime = **k=16 questions per
  session**, one shared persistent state. Retriever: global BM25 over a 74.9k-doc corpus (dense tested
  as an ablation).
- **Eval:** 18 seeded sessions × 2 seeds = **576 question-instances per arm**, paired by
  (seed, session, position).
- **Statistics:** bootstrap 95% CIs (5,000 resamples), and **paired** tests matched by
  (seed, session, position) — much higher power than marginal comparison, and the standard we hold all
  claims to. "SIG" = 95% CI excludes 0.
- **Metrics:** F1 (token overlap), EM (exact), **lenient** (number-canonicalized + alias/containment),
  **LLM-judge** (self-judge caveat flagged), **cond-F1** (quality among answered), **answer rate**
  (coverage), **context cost** (mean window tokens/turn), and — for robustness — **poison-adoption**
  (fraction of answers equal to the planted lie).

---

## 3. All experiments, results, and findings

### 3.1 Core comparison (clean k=16, 6 arms)

| Arm | F1 | EM | cond-F1 | answ% | ctx (tok) |
|-----|----|----|---------|-------|-----------|
| **belief_soft (ours, best)** | **23.9** | 18.2 | 24.0 | 100 | 588 (flat) |
| compaction (uncapped, fair baseline) | 23.4 | 18.9 | **35.4** | 66 | 669 (flat) |
| belief_term_v2 (fixed-12) | 21.6 | 17.0 | 21.7 | 100 | 587 (flat) |
| belief_step_v2 (dense/step reward) | 16.1 | 12.7 | — | 66 | 592 |
| edl_norl (architecture, NO RL) | 12.4 | 7.6 | — | 54 | 585 |
| summarize_only (no RL) | 9.8 | 6.2 | — | 28 | 978→1817 |
| fifo (no state, no RL) | 1.0 | 0.5 | — | 2 | →3646 |

**Findings:**
- **RL is load-bearing:** the architecture with no RL (edl_norl 12.4) is far below the RL-trained belief
  arm (21.6) and the baseline. Gating alone doesn't win; the trained policy extracts the accuracy.
- **Step-wise/dense reward HURTS (−4.0 SIG):** it reward-hacks the retrieval bonus — over-searches
  (turns 4.4→7.0), floods the ignore-buffer, and **stops answering** (100%→66%). Use terminal reward.
- **Bounded context is the structural win:** belief arms hold ~590 tok flat across all 16 positions;
  summary/FIFO balloon (1817 / 3646) and FIFO's accuracy collapses to 0 after position 0.

### 3.2 Fairness correction (critical)

The as-run CompactionRL had a compaction-operation cap (`3 × 16 = 48`/session); it **exhausted the cap
mid-session** and then force-closed questions unanswered (100% of its 243 abstentions were budget-wall
force-closes after n_comp hit ~48). The belief arm's eviction is *uncapped and free*, so this was an
unfair asymmetry that inflated our coverage advantage.

**Uncapped re-run:** CompactionRL rises to F1 23.4 (from 20.1), answer rate 66%, context flat ~669
(the earlier growth to 1146 was the cap, not the method). **Paired belief_soft − uncapped: +0.5 n.s.
overall, and belief loses at depth.** *This reversed the earlier apparent belief advantage into a tie,
and is the reason all subsequent comparisons use the uncapped baseline.* When it answers, CompactionRL
is much more accurate (cond-F1 35.4 vs our 24.0).

### 3.3 Metric debiasing (pass rate)

Re-scored all arms with EM / lenient / LLM-judge, abstention = fail:

| Arm | lenient-pass | judge-pass | vs baseline (paired) |
|-----|--------------|------------|----------------------|
| belief_soft (ours) | 22.0 | 24.0 | +1.9 / +2.3  **n.s.** |
| compaction | 20.1 | 21.7 | — |

**Finding:** the parity conclusion is **robust to metric debiasing** — no metric turns the tie into a
win. EM badly understated the no-RL arm (5.7 EM vs 15.5 lenient), validating the exercise.

### 3.4 Poison robustness — the core-motivation test (decisive)

Poisoned corpus: 2 adversarial docs/question asserting a surface-type-matched wrong answer with fake
corroboration, titled to rank alongside genuine evidence. Metric: **poison-adoption** (isolates state
contamination from retrieval crowding, which hits both arms' F1 equally).

| Arm | answ% | F1(poison) | adopt% (committed answers) |
|-----|-------|-----------|----------------------------|
| belief_soft (ours) | 99 | 14.6 | **9.9** |
| compaction (uncapped) | 68 | 14.9 | 19.3 |

**Paired, same questions both answered (n=392): belief − compaction = −8.7 [−13.0, −4.3] SIG**
(belief 10.7% vs compaction 19.4%). **The gated state adopts the planted lie at half the rate.** The
gate quarantines/rejects the adversarial claims; the free-form summary absorbs the fake corroboration
and repeats the lie. *Caveat:* the unconditional test is borderline (−3.3 n.s.) because CompactionRL
abstains 32% under poison (an abstention isn't an adoption); on the like-for-like comparison the gate
wins cleanly. F1-drop is similar (~−9 both) because poison also crowds gold out of retrieval.

### 3.5 Representation experiments

| Change | Result | Finding |
|--------|--------|---------|
| Soft/dynamic budget (zero-shot) | F1 21.6→**23.9**, deep deficit −6.2 SIG → −4.6 n.s. | **Works, free** — non-truncating variable-length claims + value-per-token eviction; the best version |
| Retrain on soft rep | F1 23.9→17.9 (−6.0 SIG) | **Collapsed** — policy learned to answer at turn ~2 (soft state looks sufficient sooner) |
| Derived beliefs (bolt-on synthesis) | cond-F1 24→**19** | **Hurt** — model-generated synthesis is itself noisy on this hard task |

### 3.6 Evidential answer-gate (approach to "answers too early") — FAILED

Block `<answer>` unless the admission head finds a question-relevant belief (p_admit ≥ τ); else force
another search. Env-level hard gate (unhackable by RL) that finally uses uncertainty for the answer
decision.

- **Inference-only, clean:** cond-F1 24→28.8 (quality up **as designed**), but answer rate 100→73% →
  overall F1 −2.9 SIG (over-abstention outweighs quality).
- **On poison:** conditional adoption **+2.5 SIG WORSE** (15.6% vs 9.9%). The gate keys on **relevance**,
  and poison is engineered to look maximally relevant → the gate green-lights answers precisely when
  poison is in state. *Relevance ≠ truth.*
- **Retrained with the gate:** collapsed (F1 3.8, answer rate 21%) — in the persistent session, stale
  prior-question beliefs dominate, the relevance-gate can't find a relevant belief, over-blocks, abstains.
- **Verdict: retired.** A workable sufficiency gate must key on **corroboration/truth** (mass≥2, low U),
  not relevance.

### 3.7 Four attempts to beat baseline on clean accuracy — ALL NEGATIVE

Target: close the synthesis deficit (cond-F1 24 vs 35).

| # | Attempt | F1 | cond-F1 | Outcome |
|---|---------|----|---------|---------|
| 4 | Dense retrieval | 21.0 | 21.0 | Null — hurt both arms; retrieval isn't the bottleneck |
| 1 | Hybrid (gated store + summary) | 5.9 | 22.8 | Failed (belief-trained ckpt can't drive hybrid window; confounded) |
| 2 | Derived beliefs | 18.8 | 19.0 | Hurt — bolt-on synthesis is noisy |
| 3 | **Session-regime training** | 22.2 | 22.2 | **Trained cleanly (no collapse!) but ties baseline; cond-F1 unmoved** |

**#3 is the key negative:** training end-to-end in the actual session regime (+ entropy bonus) finally
**fixed the collapse** (turns 4.2→5.8, answered 100%, healthiest retrain in the study) — but still did
not beat baseline (−1.3 n.s. overall, −7.8 SIG deep) and did not lift cond-F1. **Convergent conclusion:
the synthesis deficit survives better retrieval, a hybrid summary, bolt-on synthesis, and end-to-end
session training. It is an architectural ceiling of the atomic-claim representation.**

---

## 4. Key findings (consolidated)

1. **Clean accuracy is parity, not a win** — robust to metric debiasing and to 4 improvement attempts.
2. **The bottleneck is a synthesis deficit** (cond-F1 24 vs 35): a bounded atomic-claim list does not
   integrate multi-hop evidence like a free-form RL-trained summary. This is the central limitation.
3. **Poison robustness is the real, significant contribution** — half the lie-adoption on committed
   answers (−8.7 SIG). This is what a free-form-summary baseline structurally cannot easily replicate.
4. **Efficiency is structural** — flat bounded context (~590 vs growing), zero summarization compute,
   full coverage.
5. **RL is load-bearing; terminal reward only** — dense/step reward reward-hacks.
6. **Rigor repeatedly overturned hasty conclusions** — the compaction cap (fairness), abstention masking
   (poison), relevance≠truth (gate), and single-q→session mismatch (collapse) each flipped an initial read.
7. **The soft/dynamic representation is the sweet spot** — and it resists further tuning; every attempt
   to improve past it (retrain, gate, dense, derived) made it worse or no better.

---

## 5. Open questions

- **Q1 (central).** Can a **structured** representation that *also synthesizes* stay gated and bounded?
  The atomic-claim store hit a cond-F1 ceiling; is there a representation (typed slots, a small trained
  synthesis module, a learned "answer belief") that integrates multi-hop evidence without becoming an
  ungated free-form summary?
- **Q2.** Is the cond-F1 ceiling the **representation** or the **model's synthesis ability**? edl_norl's
  low quality suggests part of it is the base model; a stronger backbone might separate these.
- **Q3.** Does the **robustness win generalize** — across attack types (numeric, entity-swap, volume),
  and against a **defended** CompactionRL (e.g., a summary prompt told to ignore unverified claims)? The
  contribution rests on this holding up.
- **Q4.** Would a **corroboration-based** sufficiency signal (mass≥2 / low U, not relevance) both avoid
  the answer-gate's failure and *further* improve poison robustness (require independent corroboration
  before answering)?
- **Q5.** Does the parity+robustness+efficiency profile **generalize** to other tasks and longer horizons
  (k=32, or a callback-retention test where a fact is established early and queried much later)?
- **Q6.** Would **unfreezing the EDL heads** (currently pretrained/frozen) and co-training them help — or
  does it break the modular "plug-in gate" story?

---

## 6. Next experiments — ranked by priority

*(Write-up / publication planning lives in a separate doc: `PAPER_PLAN.md`. This section is
experiments only.)*

**P1 — Harden the robustness claim (the contribution).** Robustness is the strongest result, so make it
bulletproof: (a) multiple attack types (numeric poison, entity-swap, high-volume distractor floods);
(b) a **defended baseline** — CompactionRL with a "distrust unverified claims" summary prompt — to show
the gate's advantage isn't just a missing prompt; (c) poison at k=32 (robustness should *grow* with
horizon). *Effort: medium (eval-only, reuses poison infra). Payoff: turns a single result into a
robustness story. Highest value-per-hour.*

**P2 — Corroboration-based sufficiency gate (salvage of the answer-gate).** Re-key the answer/robustness
gate on **mass≥2 / low uncertainty** instead of relevance. Directly addresses the "relevance≠truth"
failure and could push poison-adoption below 10.7% by requiring independent corroboration before
answering. *Effort: low-medium. Payoff: could strengthen P1's robustness win; cheap to try.*

**P3 — A synthesizing structured representation (the only path to a clean-accuracy win).** The four
attempts show tweaks won't close the synthesis deficit; a genuinely different representation is needed —
e.g., typed answer-slots the policy fills, or a small **trained** synthesis head that composes 2+ gated
claims into a derived belief (trained end-to-end, unlike the noisy bolt-on in #2). *Effort: high (new
architecture). Payoff: high but uncertain — this is research, not tuning.*

**P4 — Generalization sweep.** Confirm the parity+robustness+efficiency profile on a second task and at
longer horizon (k=32) + a clean callback-retention probe (establish fact early, query late with search
disabled). *Effort: medium. Payoff: external validity.*

**P5 — Co-train the EDL heads.** Unfreeze the cascade and fine-tune with the policy; test whether a
task-adapted gate improves admission precision / robustness. *Effort: medium-high. Payoff: uncertain;
risks the modular-gate framing. Lowest priority.*

---

## 7. Proposed direction: soft EDL-*in*-RL (decouple the uncertainty signal from hard gating)

**Synthesis of the whole study.** We bundled two separable things into one architecture:
- **(a) a hard, discrete, structured state** (the bounded atomic-claim belief list, admit/reject) — this
  is what **caps clean accuracy** (the synthesis deficit, §3.7), and
- **(b) the EDL uncertainty signal** — this is what **buys poison robustness** (§3.4).

The evidence says (a) is the liability and (b) is the asset — and they are independent. M2 already
showed *soft* uncertainty-as-salience beats a *hard* uncertainty write-gate; the synthesis deficit is
specific to the discrete representation, not to the EDL signal. **The proposed direction is therefore:
drop the hard gate, keep the EDL signal, and wire it *softly into free-form RL* — so the model keeps
the summary's synthesis strength (clean accuracy) while gaining the gate's robustness.**

### Hypotheses

- **H1.** A free-form (CompactionRL) summary agent that can *see* per-claim EDL confidence will learn to
  discount low-evidence claims, retaining clean-accuracy (cond-F1 ≈ 35) **and** dropping poison-adoption
  below the summary baseline's 19% — i.e., synthesis-strength accuracy *and* robustness from one model.
- **H2.** The confidence signal is only learnable if training includes adversarial examples: on
  all-clean data the tags are uninformative, so the policy ignores them. Poison/noise-augmented training
  is necessary for H1 to materialize.
- **H3 (soft ≻ hard).** Confidence-weighted (soft) influence on the state beats binary admit/reject at
  matched robustness, because it never discards information that synthesis needs.

### Three integration channels (complementary, not alternatives)

1. **EDL in the policy (input) — the core.** Annotate each retrieved claim in a *free-form* acting
   window with its EDL confidence, e.g. `[conf 0.31] "…"`. The policy stays free-form (synthesizes),
   but can now distrust shaky evidence. Soft — no hard discard, no synthesis loss.
2. **EDL in the reward — poison-augmented *terminal* reward only.** Train on a mix (~30–50%) of
   poisoned/noisy sessions so trusting a flagged claim → wrong answer → low reward (makes the tag
   learnable, per H2). **Avoid dense EDL shaping** — §3.1 showed dense/step rewards reward-hack.
3. **EDL in the state-update — soft, not hard.** If any structured memory is kept, make a claim's
   influence ∝ (1−U) rather than binary in/out (generalizes the M2 result).

### Concrete first experiment — "EDL-tagged compaction with poison-augmented RL"

- Backbone: free-form CompactionRL summary (synthesis intact).
- Channel 1: EDL confidence tags injected into the acting window.
- Channel 2: `--poison_frac ≈ 0.3–0.5` of training sessions poisoned/noisy; terminal reward only.
- Eval (existing harnesses): clean cond-F1 (target: retain ~35) **and** poison-adoption (target: below
  the 19% summary baseline). Success = the result hard gating could not give — accuracy *and* robustness
  in one RL-trained model.
- Buildable on what exists: EDL heads already emit the tags; the CompactionRL engine exists;
  `make_poison.py` / `make_noise.py` already generate the augmented training data.

### Is EDL jointly trained during RL? — frozen first, joint only if warranted

- **Default: EDL frozen** (a fixed confidence feature). Note a hard constraint: if the tag is injected
  as **text**, it is a non-differentiable discretization — RL gradients *cannot* reach the EDL heads, so
  EDL is necessarily frozen in the text-tag design. Frozen also isolates the question "can the policy
  *use* the signal?" and reuses the fact that frozen EDL already delivered the §3.4 poison win.
- **Joint training is a distinct, higher-risk variant** (this report's P5). It requires a
  **differentiable** EDL→policy connection (inject EDL logits as a continuous feature / gating scalar,
  not text). *Gain:* task-adapts the general gate into a sharper corpus-specific poison detector.
  *Risks:* (i) destroys the pretrained heads' general calibration; (ii) weak credit assignment — the
  small heads sit at the end of a long, noisy RL chain; (iii) RL instability / degenerate
  policy-ignores-tag equilibria (seen twice already).
- **Decision rule:** run the frozen version first. Move to joint training only if the frozen signal
  proves *under-calibrated for this corpus's poison* (i.e., the policy would benefit from a sharper
  detector than the pretrained heads provide). Structure the injection point so it can later be swapped
  from text-tag (frozen) to continuous-feature (co-trainable) without reworking the engine.

---

## 8. One-paragraph conclusion

The EDL-gated belief-state agent **matches** a fairly-configured CompactionRL on clean multi-hop QA
accuracy (23.9 vs 23.4 F1, n.s., robust across EM/lenient/judge) while using **bounded, ~12%-lower
context, zero summarization compute, and full answer coverage**, and — the central result — it is
**significantly more robust to corpus poisoning**, adopting planted lies at half the rate on
like-for-like committed answers (−8.7 SIG). It does **not** improve clean accuracy: a bounded
atomic-claim representation cannot synthesize multi-hop evidence as well as a free-form RL-trained
summary, and this ceiling survived four independent attempts to break it (better retrieval, a hybrid
summary, bolt-on synthesis, and end-to-end session training). The honest, defensible contribution is
**efficient, poison-robust agent memory at parity accuracy** — with the accuracy ceiling itself
established as an architectural, not incidental, limit.
