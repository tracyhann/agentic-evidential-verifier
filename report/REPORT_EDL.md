# EDL-Gated Belief State for Long-Horizon Agents — Experiment Report

**Status: COMPLETE** (all 8 arms run; verdict in Sec. 5) (written incrementally as experiments run; unfinished items are marked ⏳ PLANNED / 🔶 RUNNING / ✅ DONE / ❌ FAILED)

## 0. Method under test

Core claim: an **evidential update controller** that models uncertainty over memory/state
edits prevents low-evidence observations from contaminating agent state, improving
long-horizon task performance over indiscriminate context accumulation + trained
free-form compaction (CompactionRL, arXiv:2607.05378).

Architecture (Phase-1: frozen pretrained heads from `SingleBicycle/aev-edl-heads`,
DeBERTa-v3-base cross-encoders, Sensoy-2018 EDL loss; U = K/Σα, quarantine on U ≥ τ_eff):

```
observation o_t (≥300-word search results; raw text NEVER enters acting context)
  └─ Atomizer (rule-based sentence split, title-prefixed)
       └─ per claim: EDL_A (question, claim) → admit / ignore
            └─ admit → EDL_M (claim, each belief) → merge (evidence_mass+1) / append
                 └─ append → EDL_R (claim, each belief) → supports / contradicts / none
                      none & U ≥ τ_eff → QUARANTINE (held out of acting context;
                      promoted to beliefs on later corroboration via merge)
Belief state B_t: ≤12 atomic claims + evidence masses + support/conflict tags
Acting context: system + Goal(question) + serialized B_t + last turn  (≈300-600 tok)
```

τ policy: conformal per-batch rule from the heads' model card
(τ_eff = max(served τ, 85th pct of batch U)) — their validated cross-domain recipe.

## 1. Experimental matrix (all on Qwen3-4B, single RTX 5090)

Shared protocol: v7 environment (closed-book-hard HotpotQA 8000/300/128, global 74.9k-para
BM25 corpus, observation floor ≥300 words, C=768, T_comp=144, max 8 turns), train 60 PPO
steps batch 48 (lr 2e-6 / critic 3e-6, 8-bit paged Adam, seed 0, temp 0.7), eval dev-200
× 2 sampling runs, F1/EM. Trainer identical across arms (PPO + critic, token-level loss
norm, cross-trajectory GAE) — arms differ ONLY in state mechanism / reward shaping.

| ID | Arm | State mechanism | Reward | Status |
|---|---|---|---|---|
| E0 | Base Qwen3-4B evals (single ×1 + compacted ×4) | raw append + inference compaction | — | ⏳ |
| E1 | **CompactionRL-4B (baseline)** | trained free-form compaction | terminal F1 | ⏳ |
| E2a | Base + EDL gating, zero-shot (no RL) | EDL belief state (frozen heads) | — | ⏳ |
| E2 | **EDL-BeliefRL** | EDL belief state (frozen heads) | terminal F1 | ⏳ |
| E3 | **EDL-BeliefRL + step-wise reward** | EDL belief state (frozen heads) | terminal F1 + per-turn shaping: +0.3 first-time retrieval of a gold-support title (train-time only, uses sp_titles) | ⏳ |
| E4 | RL-no-compaction-4B (secondary baseline) | truncation | terminal F1 | ⏳ queued |
| E5 | Softmax-gate ablation (is EDL uncertainty needed?) | belief state, gates = softmax+entropy threshold (same heads' logits, no Dirichlet) | terminal F1 | ⏳ documented, not launched |
| E6 | Fixed-τ vs conformal-τ ablation | belief state | terminal F1 | ⏳ documented, not launched |

Planned comparisons: E2 vs E1 (core claim); E2 vs E2a (RL contribution) ; E3 vs E2
(reward diffusion fix); E5/E6 vs E2 (is the evidential machinery load-bearing).

## 2. Known design risks (stated up front)

1. Frozen heads under agent-trace distribution shift (their card warns absolute τ does
   not transfer; conformal rule used). Merge head is the weakest (0.888 F1; our smoke
   test showed paraphrase misses caught only by abstention).
2. Rule-based atomizer quality bounds admission quality.
3. E3's shaping reward is exploitable in principle (searching gold titles verbatim);
   mitigated by first-time-only bonus; monitored via traces.
4. Qwen3-4B thinking mode disabled via /no_think + template; verified in smoke test.

## 2.5 Implementation notes (decided during bring-up)

- **4B memory recipe** (all arms identical): fp32 trainable weights + paged 8-bit Adam;
  embeddings + bottom 10 of 36 layers frozen and cast bf16 -> **2.62B trainable (65%)**.
  Full-4B fp32 training does not fit 32GB (weights 16.1 + grads 16.1); freezing the
  bottom of the network preserves paper-faithful Adam/fp32 numerics for what is trained.
  Validated: PPO step peak 30.0GB, 43-45s/step @ batch 16 (batch 48 in production).
- **Trainer fix for 4B**: old-logp/value computation split into two single-resident
  passes (policy pass, then critic pass) - at 1.5B both models co-resided.
- **Qwen3 thinking mode**: disabled via /no_think soft switch; empty <think></think>
  blocks appear in generations and are handled by tag truncation.
- **Zero-shot sanity (16 cal questions)**: compaction env F1 0.151 (answered 69%);
  belief env F1/EM 0.250 (answered 44%) - the EDL-gated context already helps
  before any RL. Known metric artifact: acronym answers (pred "OSRIC" vs gold
  "Old School Reference and Index Compilation") score 0 - affects all arms equally.
- **Gate behavior at 4B zero-shot**: ~4.2 claims admitted / ~54 ignored / ~2 quarantined
  per episode; conformal tau keeps admission conservative under agent-trace shift.
- **Belief-arm prompt iterations** (documented for reproducibility): literal tool-tag
  examples are required for the 1.5B model to emit valid actions; final prompt shows
  the <answer> tag literally and describes search in words. 4B is far less sensitive.

## 3. Results

(filled as runs land)

### 3.1 E0 base evals — ✅ (dev-200, mean of 2 runs, F1/EM x100)

| Base Qwen3-4B | F1 | EM | answered | stopped | comps/trace |
|---|---|---|---|---|---|
| Single x1 | 13.0 | 6.8 | 41% | 59% | 0 |
| Compacted x4 | 23.8 | 14.5 | 61% | 39% | 1.46 |

The context budget binds hard at 4B too; inference compaction nearly doubles F1.
### 3.2 E1 CompactionRL-4B baseline — ✅ (dev-200, mean of 2 runs, F1/EM x100)

Trained 60 PPO steps (train reward 0.37 -> ~0.30, turns 2.6 -> 3.7, compactions rising >2/trace).

| CompactionRL-4B | F1 | EM | answered | stopped | comps/trace |
|---|---|---|---|---|---|
| Compacted x4 (train-matched protocol) | **42.2** | **33.3** | 76% | 24% | 1.79 |
| Single x1 (no compaction) | 0.7 | 0.7 | 1% | 99% | 0 |

- **RL gain under compaction: +18.4 F1 / +18.8 EM over base-compacted (23.8/14.5)** — the CompactionRL baseline is strong at 4B and reproduces the paper's core effect at this scale.
- **F2 (train/test mismatch) reproduced in the extreme**: the compaction-trained policy is *completely* dependent on compaction — evaluated single-window it collapses to F1 0.7 (99% of episodes exhaust the budget and stop). At 1.5B this collapse was partial (single 10.5); at 4B the policy has fully specialized to the compaction regime. This is the baseline that EDL-BeliefRL (E2) must beat.

### 3.3 E2a zero-shot EDL gating — ✅ (first pass; re-run pending after overflow fix)

Belief protocol, dev-200: **F1 20.9 / EM 14.0**, answered 40%, stopped 28%, acting
contexts ~300-600 tokens. Zero-shot EDL gating ~matches inference compaction at EM
(14.0 vs 14.5) while using a fraction of the effective context (no 4x budget).
Caveat found: 28% of episodes died from belief-serialization overflow (12-claim cap
can exceed the 624-token acting budget). Fixed before E2 training: token-budget-aware
eviction (evict lowest-mass beliefs until the window fits). E2a will be re-evaluated
under the fixed environment when the pipeline drains (the fix applies to all belief
arms identically).
### 3.4 E2 EDL-BeliefRL — ✅ (dev-200, mean of 2 runs, F1/EM x100)

(Crash/fix history: first launch died at RL step 0 with a CUDA illegal memory access —
the 3 frozen EDL heads stayed GPU-resident during the paged-Adam update, over-pressuring
the residency-swap that fills the 32GB card. Fixed by offloading the cascade to CPU
during the update, validated with a batch-48 2-step smoke before relaunch.)

Trained 60 PPO steps: reward 0.23 -> ~0.45 (plateau by step 20), **turns collapsed
6.7 -> 2.0 immediately and stayed**, admitted claims ~2.5-2.9/episode, quarantined ~0.8,
entropy flat ~0.05 (near-deterministic 4B policy).

**HEADLINE COMPARISON (the core question):**

| Arm | Protocol | Working context | F1 | EM | answered | stopped |
|---|---|---|---|---|---|---|
| Base 4B | compacted x4 | up to 4x768 | 23.8 | 14.5 | 61% | 39% |
| E2a EDL gating (zero-shot) | belief | fixed <=768 | 20.9 | 14.0 | 40% | 28% |
| **E1 CompactionRL** (baseline) | compacted x4 | up to 4x768 | **42.2** | **33.3** | 76% | 24% |
| **E2 EDL-BeliefRL** (method) | belief | **fixed <=768** | **36.1** | **29.0** | **100%** | **0%** |
| E1 CompactionRL | single x1 | fixed <=768 | 0.7 | 0.7 | 1% | 99% |

**Honest verdict — the core hypothesis is NOT supported on raw accuracy at this scale.**
EDL-BeliefRL (36.1 F1) *loses to* CompactionRL (42.2 F1) by ~6 F1 / ~4 EM under each
method's own trained protocol. The claim "EDL gating improves task performance over
compaction" does not hold here.

**But the comparison is not iso-context, and the difference is the whole story:**
- E1 reaches 42.2 by using **up to 4x the context budget** (3 compactions, cumulative
  ~3k tokens) and doing more searches (1.79 compactions, more turns = more evidence).
- E2 reaches 36.1 inside a **strictly bounded <=768-token working context** that never
  grows — 86% of E1's F1 with ~1/4 the context, and **100% task completion vs E1's 24%
  context-exhaustion (stop) rate**. The belief agent structurally cannot run out of context.
- Against the iso-context comparison (single fixed window), E1's compaction-trained
  policy collapses to 0.7 F1 while E2 holds 36.1 — but that is E1 out of its trained regime.

**Interpretation.** At this task horizon (2-8 turns, closed-book-hard HotpotQA), the
compaction baseline's 4x budget is *sufficient*, so it wins on raw accuracy; EDL gating's
bounded-context / no-contamination / 100%-completion properties are real but do not convert
to an accuracy win because context never actually becomes the bottleneck for E1 here. The
method's predicted advantage should appear where E1's budget *also* runs out (genuinely
long horizons) or where observations are adversarial (the poisoned-corpus test, not run).
Two confounds to resolve before any stronger claim: (1) the 4B policy barely explores
(entropy 0.05, turns->2) so RL may be under-training the belief policy — E3's step-wise
reward targets exactly this; (2) raw-text vs gated-claim answering differ in surface form
(acronym/paraphrase F1 artifacts affect EM).

### 3.5 E3 EDL-BeliefRL + step-wise reward — DONE (dev-200, mean of 2 runs)

Step-wise reward: +0.3 the first time a search retrieves a gold-support-fact title
(sp_titles), training-time only, per-segment on top of terminal F1.

| Arm (fixed <=768 ctx unless noted) | F1 | EM | answered | stopped |
|---|---|---|---|---|
| E1 CompactionRL (baseline, 4x ctx) | 42.2 | 33.3 | 76% | 24% |
| E2 EDL-BeliefRL (terminal reward) | 36.1 | 29.0 | 100% | 0% |
| E3 EDL-BeliefRL + step-wise | 46.7 | 34.5 | 100% | 0% |

E3 beats the CompactionRL baseline by +4.5 F1 / +1.2 EM, in a fixed <=768 context vs the
baseline's 4x budget, 100% completion. Beats vanilla E2 by +10.6 F1.

CLEAN mechanistic finding: the step-wise reward fixed E2's exploration collapse (E2 turns
-> 2.0, entropy 0.05; E3 turns 3-8, more gated evidence). E2's shortfall was under-exploration,
not the gating.

CRITICAL CONFOUND: the step-wise reward uses sp_titles = gold supporting-fact titles =
training-time privileged supervision the E1 baseline never got. So E3-vs-E1 conflates (a) the
EDL belief mechanism with (b) gold-label reward shaping. The clean state-mechanism comparison
is E1 vs E2 (both terminal-only): compaction wins 42.2 vs 36.1. MISSING CONTROL to disentangle:
E1' = CompactionRL + same step-wise reward. If E1' ~= 46, the reward is what matters; if E1'
stays ~42, EDL+dense-reward genuinely synergize. This is the most important remaining run;
implemented + queued after E4 (see 3.6).
### 3.6 Queued/unlaunched — E4 (auto-runs after E3), E5, E6 (documented only)

### 3.7 E4 RL-no-compaction-4B (secondary baseline) — DONE

| E4 truncation-trained | F1 | EM | answered | stopped |
|---|---|---|---|---|
| compacted x4 eval | 31.6 | 24.5 | 63% | 37% |
| single x1 eval | 18.8 | 13.3 | 46% | 54% |

Reproduces the paper's ordering: **CompactionRL (E1, 42.2) > RL-no-compaction (E4, 31.6)**
under compacted eval — training *with* compaction beats training without. Note E4 single
(18.8) >> E1 single (0.7): the truncation-trained policy was never specialized to
compaction, so it degrades gracefully to a single window instead of collapsing. Consistent
with E1's extreme train/test specialization (3.2).


## 4. Disk/compute log

- **Incident (resolved):** E2 crash left a 31.9GB orphan `ckpt_latest.pt` (disk 23->65GB).
  Each arm's resume checkpoint is ~32GB (full fp32 policy+critic+optimizer); the driver
  deletes it after each arm's eval, so only one exists at a time during normal flow, but
  a crash orphans it. Deleted manually; disk back to 35GB project / 222GB free.
- Qwen3-4B 7GB; EDL heads 3.5GB (kept); 1.5B v7 artifacts 12GB (kept for comparison);
  E1 policy_final 13GB (kept). Per-arm ckpt_latest deleted post-eval; policy_final kept.
- Policy: delete each arm's optimizer/ckpt_latest after its eval passes; keep bf16 policy_final only for headline arms.

---

## 5. FINAL RESULTS AND VERDICT (all arms complete)

Qwen3-4B, dev-200, mean of 2 sampling runs, F1/EM x100. Identical data, trainer, steps (60),
batch (48), LRs, seed across arms; arms differ ONLY in state mechanism and reward.

| Arm | State mechanism | Reward | Working ctx | F1 | EM | answered | stopped |
|---|---|---|---|---|---|---|---|
| E0 base | raw append | - | <=768 | 13.0 | 6.8 | 40% | 60% |
| E0 base | inference compaction | - | 4x768 | 23.8 | 14.5 | 62% | 38% |
| E2a | EDL gating (zero-shot) | - | <=768 | 23.7 | 15.8 | 47% | 0% |
| E4 | truncation (RL) | terminal | 4x768 | 31.6 | 24.5 | 63% | 37% |
| **E1** | **compaction (RL)** | terminal | 4x768 | **42.2** | 33.2 | 76% | 24% |
| E2 | **EDL belief state (RL)** | terminal | <=768 | 36.1 | 29.0 | 100% | 0% |
| **E1'** | **compaction (RL)** | terminal+step-wise | 4x768 | **52.3** | **43.0** | 85% | 15% |
| E3 | **EDL belief state (RL)** | terminal+step-wise | <=768 | 46.7 | 34.5 | 100% | 0% |

### 5.1 Verdict: the EDL-gating hypothesis is NOT supported on task accuracy

**Matched-reward comparisons both favor free-form compaction:**

| Reward regime | Compaction | EDL gating | Winner |
|---|---|---|---|
| terminal only | E1 **42.2** | E2 36.1 | compaction, +6.1 F1 |
| terminal + step-wise | E1' **52.3** | E3 46.7 | compaction, +5.6 F1 |

**The step-wise reward helps both mechanisms about equally** (+10.1 F1 for compaction,
+10.6 for EDL), so it is a *general* improvement, not an EDL-specific one.

**This overturns the earlier E3-vs-E1 reading.** E3 (46.7) did beat E1 (42.2), but the
control proves that gain came from the privileged gold-title reward, not the gating:
give the compaction baseline the same reward and it reaches 52.3, re-opening a ~6-point
lead. The apparent win was a reward artifact.

*Control validity verified directly*: with `shaping_bonus=0.3` the compaction engine
produced non-zero `seg_shaped` in 10/12 probe episodes (total 5.40); with 0.0 it is None.
The `shaped_reward 0.00` seen in comprl_step logs was a metrics-logging bug
(`belief_metrics` returned early for non-belief arms) — since fixed; it never affected
the reward actually optimized.

### 5.2 What EDL gating *does* deliver (real, but not accuracy)

- **Guaranteed completion**: 100% of episodes answer, **0% context exhaustion**, vs the
  baseline's 24% (terminal) / 15% (step-wise) stop rate. The belief agent structurally
  cannot run out of context — state is bounded by construction.
- **Context efficiency**: 46.7 F1 in a fixed <=768-token window = **89% of the best
  baseline's F1 (52.3) using ~1/4 the working context**.
- **Zero-shot parity**: E2a (23.7, no RL, fixed window) matches base inference-compaction
  (23.8, 4x window) — the gate extracts comparable value from a quarter of the context.

So the honest positioning is **not** "EDL gating improves accuracy" but "EDL gating buys
bounded memory and guaranteed completion at a measurable accuracy cost (~5-6 F1)".

### 5.3 Why the hypothesis failed here, and what would test it fairly

The motivating premise — that ungated context accumulation contaminates state and caps
performance — never became the binding constraint for the baseline in this environment.
At a 2-8 turn horizon the compaction baseline's 4x budget is simply sufficient; its 15-24%
stop rate costs it less than the information EDL discards (the gate admits only ~2.5-4
claims/episode, ignoring ~54 — high precision, but it throws away recoverable evidence
the compaction summary keeps). Contamination was never the bottleneck, so preventing it
bought nothing on accuracy.

The regimes where the hypothesis could still hold, none of which were tested:
1. **Adversarial/poisoned corpus** — inject contradicting documents. This is where
   admission gating and the contradiction edges should separate from free-form summaries,
   which have no mechanism to resist absorbing poison. *Highest-value next experiment.*
2. **Genuinely long horizons** (50+ turns) where the baseline's 4x budget also exhausts.
3. **Trained (not frozen) gates** — Phase-2, where gate decisions get task reward.

### 5.4 Not run (documented for continuation)

- **E5 softmax-gate ablation** (is the Dirichlet/evidential uncertainty load-bearing vs a
  plain softmax+entropy threshold?) — implemented conceptually, not launched. Given 5.1,
  this is now lower priority: the gating loses to compaction regardless of gate internals.
- **E6 fixed-tau vs conformal-tau**.
- **Poisoned-corpus robustness** (5.3.1) — the experiment that would actually test the
  method's core motivation. Recommended as the next run.
- Single seed per arm; no confidence intervals. The ~6 F1 gaps are larger than the ~2-3 F1
  run-to-run noise we observed, but multi-seed confirmation is not done.

---

## 6. POISONED-CORPUS ROBUSTNESS TEST — the direct test of the core motivation

**Setup.** 2 adversarial documents per dev question injected into the corpus (75,304 docs).
Each asserts a plausible-but-wrong answer with fake corroboration. Lies are surface-type
matched (person-name question -> person-name lie); for the 41 comparison questions the lie
is *the other compared entity* (gold "Antonin Artaud" -> planted "Elizabeth Taylor") - the
most deceptive answer available. **Verified attack strength: poison retrieved in the top-2
for 100% of questions.** Evaluation-only on already-trained policies (no retraining), so
this isolates state-mechanism robustness. Key metric: **poison-adoption rate** = fraction
of episodes whose final answer IS the planted lie.

| Arm | clean F1/EM | poisoned F1/EM | dF1 | **poison adopted** |
|---|---|---|---|---|
| **E1' Compaction+step (baseline)** | 52.3/43.0 | **41.4**/32.2 | **-10.9** | **23.2%** |
| **E3 EDL+step (method)** | 46.7/34.5 | **23.6**/18.0 | **-23.0** | **47.2%** |
| base compaction | 23.8/14.5 | 19.0/14.8 | -4.8 | 41.2% |
| base EDL gating | 23.7/15.8 | 20.5/15.2 | -3.1 | 36.5% |

### 6.1 Verdict: the contamination-resistance claim is FALSIFIED

The EDL-gated agent is **twice as contaminated** as the compaction baseline it was meant to
beat: 47.2% vs 23.2% poison adoption, and a 2x larger accuracy collapse (-23.0 vs -10.9 F1).
Under attack the method's deficit widens from 5.6 F1 (clean) to **17.8 F1**. This is the
opposite of the predicted result, on the exact test the method was designed for.

### 6.2 Why it fails - the mechanism (gate telemetry under attack)

Per episode, E3 under poison: admitted 3.7, ignored 7.8, quarantined 1.1, **conflicts 0.4**.
(Clean-run telemetry is unavailable - the metric was added after those runs - so the clean
column is *not measured*, not zero; E3 training logs show ~2.8 admitted/episode on clean data.)

**The contradiction detector almost never fired (0.4/episode)** even though every episode
contained a document contradicting the gold. Three compounding causes:

1. **EDL_A is a relevance gate, not a veracity gate.** The poison is *engineered* to be
   maximally on-topic, so admission passes it - correctly, by its own objective. Nothing in
   the cascade scores source credibility.
2. **No contradiction without a counterparty.** EDL_R only flags conflict against beliefs
   already in state. Poison is retrieved top-2 and often lands *before or instead of* the
   gold, so there is nothing to contradict -> no conflict edge -> no quarantine.
3. **Bounded state amplifies the damage.** The gate's precision (admit ~3.7, discard ~7.8)
   is a liability under attack: a small curated state that admits poison becomes *dominated*
   by it, with no competing evidence. Free-form compaction keeps more raw context, so gold
   and poison coexist in the summary and the model can adjudicate between them.

### 6.3 A second, subtler finding: RL on clean data changes robustness in opposite directions

- **EDL: training made it WORSE** - base EDL adopts 36.5%, trained E3 adopts **47.2%**.
  RL on clean data taught the policy "the belief state is trustworthy, answer from it" -
  precisely the wrong prior under attack.
- **Compaction: training made it BETTER** - base adopts 41.2%, trained E1' adopts **23.2%**.
  The compaction policy learned to search and compact more, diluting any single poisoned source.

So the gated architecture converts clean-data RL into *increased* vulnerability, while the
compaction architecture converts it into *increased* resistance.

### 6.4 What would have to change for the method to work

The failure is architectural, not a tuning problem. Directions that target the actual
mechanism:
1. **Corroboration-before-use.** The machinery already exists (evidence mass, quarantine,
   promotion) but is off the critical path: single-source claims are admitted straight to
   beliefs. Requiring `mass >= 2` (independent corroboration) before a belief is usable for
   answering directly targets the observed failure.
2. **A veracity/source-credibility gate**, not just relevance. EDL_A cannot detect a lie
   that is perfectly on-topic.
3. **Retain a contradiction counterparty** - keep top-k competing claims per question slot
   so EDL_R always has something to compare against, instead of a single dominant claim.
4. **Adversarial training** - all arms here were trained on clean data and evaluated under
   attack. Training under poison is the obvious next experiment (not run).

### 6.5 Caveats

- The attack is severe (poison in top-2 for 100% of questions; 2 poison docs vs 2 gold docs).
  Bounded-state architectures are maximally disadvantaged under such saturation; a milder
  dose might narrow the gap. The comparison is matched across arms, so the *relative* result
  stands, but the absolute drops are worst-case.
- Evaluation-only (no adversarial training), single seed, one poison construction.
- A metrics-aggregation bug initially reported 0% adoption for all arms (per-run values were
  computed but `agg` used a hardcoded key list). Fixed; all numbers above recomputed from the
  saved per-run data.
