# Report 4 — Long-Horizon Study: EDL-Gated Belief State vs. Compaction, Summarization, and FIFO

**Backbone:** Qwen3-4B (identical across all arms). **Hardware:** single RTX 5090 (32 GB).
**Task:** multi-question HotpotQA sessions, **k = 16 questions per session**, one shared agent
state carried across all 16 (the long-horizon regime). **Retriever:** dense (bge-small-en-v1.5).
**Eval:** 18 seeded sessions x 2 seeds = **576 question-instances per arm**, paired by
(seed, session, position) across arms. Bootstrap 95% CIs (5000 resamples).

---

## 0. What this report tests

The method's thesis: *an evidential update controller that models uncertainty over state edits
and prevents low-evidence observations from contaminating the agent state should hold the working
context **bounded** and **clean** across a long horizon, where free-form summarization drifts and
naive context accumulation explodes.*

Report 4 is the decisive head-to-head. Six arms, same backbone, same task, same eval:

| # | Arm | State representation | Trained? | Reward |
|---|-----|----------------------|----------|--------|
| 1 | `compaction` | free-form running summary (CompactionRL) | RL | terminal F1 |
| 2 | **`belief_term_v2`** | **EDL-gated bounded belief list (ours)** | **RL** | **terminal F1** |
| 3 | `belief_step_v2` | EDL-gated bounded belief list (ours) | RL | terminal + step-wise dense |
| 4 | `edl_norl` | EDL-gated bounded belief list (ours) | **no RL** (zero-shot base) | — |
| 5 | `summarize_only` | free-form running summary | no RL (zero-shot base) | — |
| 6 | `fifo` | sliding-window raw context (no state) | no RL (zero-shot base) | — |

Arms 2/3 use the **fixed clause-splitting atomizer (v2)**: long observation sentences are split
into self-contained, title-prefixed sub-claims instead of being hard-truncated at a word cap
(Report 3 found the v1 cap silently dropped answer-bearing clauses on ~35%+ of long docs).

---

## 1. Headline results

### 1.1 Marginal (all 576 instances pooled; x100)

| Arm | F1 [95% CI] | EM [95% CI] | **Context cost** (mean tok/turn) |
|-----|-------------|-------------|----------------------------------|
| **belief_term_v2 (ours)** | **21.6 [18.3, 24.9]** | **17.0 [13.9, 20.1]** | **587 tok** |
| compaction (CompactionRL) | 20.1 [17.0, 23.2] | 16.1 [13.2, 19.3] | 748 tok |
| belief_step_v2 (ours+dense) | 16.1 [13.2, 18.9] | 12.7 [10.1, 15.5] | 592 tok |
| edl_norl (ours, no RL) | 12.4 [10.0, 14.8] | 7.6 [5.6, 9.9] | 585 tok |
| summarize_only | 9.8 [7.7, 12.1] | 6.2 [4.3, 8.3] | 978 tok |
| fifo | 1.0 [0.3, 1.8] | 0.5 [0.0, 1.2] | 2125 tok |

### 1.2 Paired vs. the compaction baseline (matched by seed+session+position; x100)

| Arm | dF1 [95% CI] | dEM [95% CI] |
|-----|--------------|--------------|
| **belief_term_v2 (ours)** | **+1.5 [-2.2, +5.4]  n.s.** | +0.9 [-2.6, +4.3]  n.s. |
| belief_step_v2 | -4.0 [-7.6, -0.5]  **SIG** | -3.5 [-6.9, +0.0]  n.s. |
| edl_norl | -7.7 [-11.2, -4.2]  **SIG** | -8.5 [-12.0, -5.2]  **SIG** |
| summarize_only | -10.3 [-13.7, -6.9]  **SIG** | -9.9 [-13.2, -6.6]  **SIG** |
| fifo | -19.1 [-22.2, -16.1]  **SIG** | -15.6 [-18.6, -12.7]  **SIG** |

**The two honest headlines:**

1. **Accuracy: our method (belief_term_v2) is a statistical tie with the strongest baseline
   (CompactionRL)** — nominally best of all six arms, but the paired advantage is not significant
   at n = 576 (+1.5 [-2.2, +5.4]).
2. **Context cost: our method wins decisively and robustly.** It matches CompactionRL's accuracy
   while feeding the policy **21% less context on average (587 vs. 748 tok)**, and — critically —
   its cost is **flat across the horizon** where every other arm's grows (Section 3).

---

## 2. Long-horizon degradation (F1 by session position)

Absolute F1 by depth band (x100):

| Arm | early (pos 0-3) | mid (pos 4-7) | **deep (pos 8-15)** | pos0->pos15 d |
|-----|-----------------|---------------|----------------------|--------------|
| **belief_term_v2 (ours)** | 36.9 | 18.8 | **15.3** | **-24.4** |
| compaction | 32.1 | 22.7 | 12.8 | -39.9 |
| belief_step_v2 | 31.7 | 10.8 | 10.9 | -26.5 |
| edl_norl | 26.1 | 10.1 | 6.6 | -30.1 |
| summarize_only | 18.7 | 13.6 | 3.5 | -40.8 |
| fifo | 4.0 | 0.0 | 0.0 | -15.8 |

- **Our method degrades least in raw terms** (-24.4 vs. compaction's -39.9). At the deepest
  position (pos 15) it holds **F1 23.9 vs. compaction's 6.7** while `summarize_only` and `fifo`
  are at **0.0**.
- **But the per-position deltas are not individually significant** at this sample size. Paired
  deep-band (pos 8-15) dF1 vs. compaction is **+2.5 [-2, +7]  n.s.** The nominal tail advantage is
  visible and directionally consistent but not yet significance-resolved (see follow-up A).
- **Non-monotonic dip in the mid band (pos 4-7):** our method leads early (+4.8) and deep (+2.5)
  but trails in the middle (-3.9). Hypothesis: the 12-belief eviction cap begins firing mid-session
  and transiently drops still-relevant claims before the policy re-corroborates them (follow-up B).
- **FIFO collapses to zero after position 0** — raw context accumulation overruns the budget
  almost immediately (Section 3), so the agent answers only the first question and then drowns.

---

## 3. Context cost — the core, robust result

Mean window tokens fed to the policy per turn, **by session position**:

| Arm | pos0 | pos4 | pos8 | pos12 | pos15 | growth |
|-----|------|------|------|-------|-------|--------|
| **belief_term_v2 (ours)** | 446 | 600 | 607 | 603 | **602** | **flat** |
| belief_step_v2 (ours) | 480 | 602 | 606 | 605 | 603 | flat |
| edl_norl (ours) | 427 | 599 | 607 | 602 | 609 | flat |
| compaction | 613 | 647 | 673 | 781 | **1146** | +87% |
| summarize_only | 604 | 813 | 764 | 1242 | **1817** | +201% |
| fifo | 643 | 1419 | 2215 | 3030 | **3646** | +467% |

**This is the thesis, validated.** The EDL-gated bounded belief state is the **only**
representation whose context cost stays flat (~600 tok) as the horizon grows to 16 questions.
CompactionRL's running summary creeps up (+87%) as it accretes prose; free-form summarization
without RL discipline balloons (+201%); raw FIFO explodes linearly (+467%) and destroys accuracy.

At the deep tail our method delivers **equal-or-better accuracy at ~half the context**
(pos15: 602 vs. compaction's 1146 tok). In a real long-horizon deployment where the budget is the
binding constraint, this is the difference between staying in-budget and falling out of it.

---

## 4. Ablations — what is load-bearing

- **RL training is necessary for the architecture.** `edl_norl` (identical EDL-gated bounded state,
  zero-shot base model, no RL) scores **12.4 F1 — significantly worse than compaction (-7.7 SIG)**
  and far below our RL-trained belief arm (21.6). The evidential gating *architecture alone does
  not win*; the RL policy trained to act against the gated state is what extracts the accuracy.
  Architecture + RL together beat the baseline on cost at matched accuracy.

- **Step-wise dense reward HURTS (clean negative result).** `belief_step_v2` (+0.3 shaping bonus
  per first-time gold-title retrieval) is **significantly worse than the terminal-reward baseline
  (-4.0 SIG)** and worse than our terminal-reward arm (16.1 vs. 21.6). **Mechanistic diagnosis:**
  the dense signal is reward-hacked — the agent learns to keep searching to farm the retrieval
  bonus instead of answering. Training-end telemetry: turns **4.4 -> 7.0**, claims ignored per
  episode **52 -> 95**, and eval answered-rate **collapses 100% -> 66%**. Terminal reward keeps the
  answering discipline; the dense retrieval bonus destroys it. **Use terminal reward.**

- **Summarize-only and FIFO are dominated everywhere**, confirming that neither free-form
  compression nor naive windowing is competitive at this horizon without the gated state.

**Clean ranking:** belief_term_v2 (ours) ~= compaction  >>  belief_step_v2 > edl_norl > summarize_only  >>  fifo.

---

## 5. Honest limitations

1. **The accuracy win is a tie, not a lead.** Our method matches CompactionRL; it does not beat it
   significantly on accuracy at n = 576. The defensible contribution is **equal accuracy at
   bounded, materially lower context cost** — an efficiency result, not an accuracy result.
2. **Task ceiling is low (~20 F1).** This is hard multi-hop QA with a lean budget; both leading arms
   sit near 20 F1. A low ceiling can mask accuracy separations between arms (follow-up D).
3. **Context cost is bounded by construction** (the `C - T_comp` budget forces eviction). A skeptic
   asks whether the bound itself caps achievable accuracy. Evidence it does *not*: `edl_norl` has the
   same bound but far worse accuracy, so the bound is not the limiter — RL is what extracts accuracy
   under it. Follow-up E tests this directly by relaxing C.
4. **Single atomizer, single cascade.** Results are for the v2 clause-splitter + the pretrained EDL
   heads; robustness to the gating threshold / atomizer granularity is not swept here.

---

## 6. Planned follow-up experiments

Ranked by how much they'd change the conclusion:

- **A — Significance-resolve the tail advantage.** The deep-band dF1 (+2.5) is directionally
  consistent but n.s. Scale to 4-6 seeds (or a larger dev pool) to tighten CIs specifically at
  pos >= 8. *Decision rule:* if the deep-band dF1 CI clears 0, we upgrade the claim from "equal
  accuracy, lower cost" to "better accuracy at depth, lower cost."
- **E — Make the budget binding.** Re-run at **lower C** (or **k = 24**) so context is the true
  constraint. Prediction: the flat-cost arms (belief) hold accuracy while compaction/summarize fall
  out of budget and collapse — converting our cost advantage into an accuracy advantage. This is the
  regime the method was designed for and the most likely path to a significant accuracy win.
- **C — Rescue the step-wise reward.** Retrain with an **answer-gated** shaping bonus (reward only
  admission of claims that actually support the eventual answer) or a **non-termination penalty**, to
  test whether dense reward can help once the reward-hacking channel is closed.
- **B — Explain the mid-band dip.** Log eviction events by position and sweep `MAX_BELIEFS` / C to
  test the "eviction fires mid-session" hypothesis; try recency-aware vs. mass-aware eviction.
- **D — Lift the task ceiling.** Run a single-hop / higher-recall variant so both leading arms move
  well above 20 F1, and check whether the arms re-separate on accuracy when the ceiling isn't
  compressing them.
- **Poison/robustness at horizon.** Report 1-2's poisoned-corpus test, but now in the k = 16 session
  regime — the gated state's contamination-resistance should matter *more* as the horizon grows.

---

## 7. One-paragraph summary

On a 16-question long-horizon QA benchmark with a shared agent state, the EDL-gated bounded belief
state (RL-trained, terminal reward, clause-split atomizer) **matches the strongest baseline,
CompactionRL, on accuracy (21.6 vs. 20.1 F1, n.s.) while holding its working context flat at ~600
tokens across the entire horizon — 21% below CompactionRL on average and ~47% below at the deep
tail, where CompactionRL's summary has grown to 1146 tokens and free-form/FIFO baselines have either
ballooned past 1800/3600 tokens or collapsed to zero accuracy.** Ablations show the RL training is
load-bearing (the architecture alone, zero-shot, is significantly worse) and that a step-wise dense
retrieval reward *hurts* by inducing search-bonus reward-hacking at the expense of answering. The
robust, defensible contribution is **bounded, non-degrading context cost at parity accuracy**; the
open question — whether the visible-but-not-yet-significant tail accuracy edge becomes a real lead —
is directly testable by making the context budget binding (follow-up E), which is the next run.

---

## 8. Pass-rate analysis (metric-debiased; added post-hoc)

F1 gives partial token credit. To test the accuracy conclusion under a **binary pass rate** (did the
agent solve the question, yes/no), we re-ran all 6 arms on the identical k=16 seeded sessions,
captured the predicted answer text, and scored PASS three ways: **EM** (exact), **lenient**
(number-canonicalized + alias/containment), and **LLM-judge** (same 4B, semantic yes/no; self-judge
caveat). **Abstention counts as a fail** under every metric (standard agentic scoring).

Pass rate (pooled 2 seeds, n=576/arm; x100):

| Arm | answ% | EM | Lenient [95% CI] | Judge [95% CI] |
|-----|-------|----|--------------------|-----------------|
| **belief_term_v2 (ours)** | 100 | 17.5 | **22.0 [18.6, 25.5]** | **24.0 [20.5, 27.4]** |
| compaction (CompactionRL) | 55 | 16.1 | 20.1 [16.8, 23.4] | 21.7 [18.2, 25.2] |
| summarize_only | 28 | 10.4 | 16.0 [13.0, 19.1] | 17.9 [14.8, 21.0] |
| edl_norl (ours, no RL) | 54 | 5.7 | 15.5 [12.5, 18.4] | 17.0 [14.1, 20.1] |
| belief_step_v2 | 66 | 11.3 | 13.9 [11.1, 16.8] | 17.5 [14.6, 20.8] |
| fifo | 2 | 0.5 | 0.7 [0.2, 1.4] | 1.0 [0.3, 1.9] |

Paired pass-rate delta vs. CompactionRL (matched seed+session+pos):

| Arm | lenient dPass | judge dPass |
|-----|---------------|-------------|
| **belief_term_v2 (ours)** | **+1.9 [-2.1, +6.1]  n.s.** | **+2.3 [-1.9, +6.4]  n.s.** |
| belief_step_v2 | -6.2 [-10.1, -2.4]  SIG | -4.2 [-8.2, -0.2]  SIG |
| edl_norl | -4.7 [-8.5, -0.9]  SIG | -4.7 [-8.5, -0.9]  SIG |
| summarize_only | -4.2 [-8.0, -0.3]  SIG | -3.8 [-7.8, +0.2]  n.s. |
| fifo | -19.4 [-22.7, -16.3]  SIG | -20.7 [-24.0, -17.4]  SIG |

**Findings:**

1. **The accuracy conclusion is robust to metric debiasing.** Our method is nominally the best arm on
   *every* pass metric (EM 17.5, lenient 22.0, judge 24.0) but remains a **statistical tie with
   CompactionRL** (lenient +1.9 n.s., judge +2.3 n.s.). Debiasing did not create a win; it confirmed
   parity. Combined with Section 3, the standing conclusion is unchanged: **equal pass rate at
   bounded, ~20% lower context.**

2. **The nominal F1 tail edge does NOT survive as a pass rate.** Deep-band (pos 8-15) paired lenient
   delta = **+0.0 [-5.6, +5.6]**. The Section-2 tail F1 gap (belief 23.9 vs. compaction 6.7 at pos15)
   was *partial-credit*, not additional full solves. **Correction to Section 2:** at depth, the arms
   pass equally often; belief's tail F1 advantage is token-overlap, not extra solved questions. This
   makes follow-up E (make the budget binding) the *only* clear remaining path to an accuracy/pass
   win, and raises the bar for it.

3. **EM severely understated the no-RL arm**, validating the debiasing exercise: `edl_norl` scores
   5.7 EM but 15.5 lenient (+9.8 gap) — the zero-shot base model emits many alias/verbose answers EM
   rejects. RL closes this: belief_term_v2's EM->lenient gap is only +4.5. So RL adds real solves
   *and* teaches concise exact-form answers. `belief_term_v2` still clearly beats `edl_norl`
   (22.0 vs. 15.5; edl_norl SIG worse than compaction), so RL remains load-bearing under pass rate.

4. **Operating-point contrast, quantified.** Our method passes 22.0% while **answering 100%** of
   questions; CompactionRL passes 20.1% but **abstains 45%** of the time (answers 55%). Same pass
   rate, opposite coverage profiles. In deployments where "no answer" is itself a failure (most
   agentic settings), full coverage at equal pass rate and ~20% lower context is the operationally
   preferable point.

5. **Step-wise reward is worse under all three pass metrics** (lenient -6.2, judge -4.2, EM -4.9, all
   SIG), confirming Section 4's reward-hacking result is metric-robust, not an F1 artifact.

---

## 9. FAIRNESS CORRECTION (important — revises Sections 1-3 conclusions)

**Prompted by a fairness challenge:** the main comparison gave CompactionRL a compaction-operation
cap of `max_compactions x n_questions = 3 x 16 = 48` per session, while the belief arm's room-making
(eviction) is **uncapped and free**. Diagnosis of CompactionRL's abstentions confirmed the asymmetry
was decisive: **100% of its 243 unanswered questions were force-closed at the 624-token budget wall
after it exhausted its 48 compactions** (answer-rate is stable ~70% through pos0-11 while cumulative
n_comp climbs, then collapses 56->33% exactly as n_comp hits 46-48 near the end of the session). So
CompactionRL was not *choosing* to abstain — it ran out of the (expensive) operations it needs to make
room, whereas the belief arm never runs out of (free) evictions.

**Fair re-run:** CompactionRL with an effectively-unlimited compaction budget (`max_compactions=100`
/question), same k=16 seeded sessions, 2 seeds.

| Arm | answ% | F1 | EM | ctx (tok) | cond F1 \| answered |
|-----|-------|----|----|-----------|---------------------|
| belief_term_v2 (ours) | 100 | 21.6 | 17.0 | 587 | 21.7 |
| compaction (capped 48, as-run) | 58 | 20.1 | 16.1 | 748 | 34.8 |
| **compaction (UNCAPPED, fair)** | 66 | **23.4** | **18.9** | 669 | 35.4 |

Paired, belief_term_v2 - uncapped compaction (matched seed+session+pos, n=576):

| Band | dF1 | dEM |
|------|-----|-----|
| Overall | -1.8 [-6.0, +2.2]  n.s. | -1.9 [-5.9, +1.9]  n.s. |
| **Deep (pos 8-15)** | **-6.2 [-11.9, -0.5]  SIG** | **-6.6 [-12.2, -1.4]  SIG** |

Context cost by depth band (mean win tokens): belief 540/603/603 (flat) vs uncapped compaction
668/678/666 (**also flat** — the Section-3 growth to 1146 was entirely the compaction-cap artifact).

### What changes

1. **The accuracy conclusion reverses at long horizon.** On a fair (uncapped) footing CompactionRL is
   nominally ahead overall (23.4 vs 21.6 F1) and **significantly ahead in the deep band (belief -6.2
   SIG)** — the very long-horizon regime this method targets. The Section-2 "nominal belief tail edge"
   was an artifact of CompactionRL's compaction cap. **Corrected claim: our method does not win on
   accuracy, and it is significantly worse at deep session positions vs. a fairly-configured baseline.**

2. **The context-footprint advantage shrinks from ~40% to ~13%** (587 vs 669). Uncapped CompactionRL
   stays flat too; its Section-3 blow-up was the cap, not the method.

3. **A real answer-quality deficit against us is exposed.** When both commit, CompactionRL is far more
   accurate (cond F1 35.4 vs our 21.7). The bounded 12-claim list yields lower-quality answers than a
   free-form synthesized summary — plausibly because multi-hop answers require synthesis across facts
   that an atomic-claim list does not support. This is the most important negative finding and a
   direct target for the method.

### Surviving, honest contribution

On a fair comparison the method is **not** an accuracy improvement over CompactionRL. Its defensible
advantages are narrower and are efficiency/robustness, not accuracy:

- **Lower per-turn compute:** zero summarization forward-passes; CompactionRL must compact constantly
  (even more so uncapped) to hold context bounded. (Belief pays only frozen small-head gating.)
- **Full answer coverage:** 100% vs 66% answered — no abstention. Operationally preferable where
  "no answer" is a failure, though CompactionRL is more accurate on the answers it does give.
- **Modestly lower, bounded context** (~13%).

### Revised follow-up priorities

- **Close the answer-quality gap (now the #1 issue).** cond F1 21.7 vs 35.4 says the belief
  *representation* is the bottleneck, not coverage. Test: (a) allow short synthesized "derived
  beliefs" (let the policy write a 1-line synthesis belief from 2+ atomic claims); (b) raise the
  belief cap / budget C so more evidence is co-resident at answer time; (c) hybrid — belief gate for
  contamination-control + a short synthesized summary for answer synthesis.
- **Re-test the original motivation on its own terms.** The method's thesis was *contamination
  resistance*, not raw accuracy. The poisoned-corpus test at k=16 (planned) is now the decisive
  experiment: if the gated state resists poisoning where CompactionRL's summary absorbs it, that is
  the real contribution — an accuracy tie on clean data plus robustness on adversarial data.
- Follow-up E (make the budget binding) is now less likely to yield an accuracy win, since uncapped
  CompactionRL also stays bounded; deprioritize.

---

## 10. Soft/dynamic claim representation (prompted by "don't use a fixed per-claim length")

**Change:** replace the fixed per-claim word cap + fixed 12-belief count with a **soft/dynamic**
representation: non-truncating atomization (claims keep their full clause content), a single **total
token budget** for the belief store, and **value-per-token eviction** (evict the belief with the worst
evidence-per-token, so a long high-value claim can outrank several short low-value ones). Number of
beliefs is no longer fixed — it floats with how much the budget can hold.

### Zero-shot (fixed-trained policy, soft representation only at inference)

| Arm | answ% | F1 | EM | ctx | cond-F1 |
|-----|-------|----|----|-----|---------|
| **belief_soft (zero-shot)** | 100 | **23.9** | 18.2 | 588 | 24.0 |
| compaction (uncapped) | 66 | 23.4 | 18.9 | 669 | 35.4 |
| belief_term_v2 (fixed-12) | 100 | 21.6 | 17.0 | 587 | 21.7 |

- **+2.3 F1 over fixed-12** (paired +2.3 [-0.5, +5.4], CI just touches 0), at the **same context cost**
  (588 vs 587). cond-F1 rose 21.7 -> 24.0.
- **Closes the gap to a fairly-configured CompactionRL:** overall paired dF1 +0.5 [-3.6, +4.6] (was
  -1.8 for fixed), and the deep-band deficit shrinks from **-6.2 SIG to -4.6 n.s.** So the soft
  representation removes the *significant* long-horizon loss identified in Section 9. **This is an
  inference-time win — no retraining needed.**
- **Remaining gap:** cond-F1 24.0 vs compaction 35.4 and deep-band EM still -6.6 SIG. Soft length
  helps but does not close the synthesis deficit (atomic claims still do not integrate like prose).

### In-distribution retrain (retrain the policy ON the soft representation) — FAILED

Hypothesis: retraining so variable-length claims are in-distribution would amplify the +2.3.
**Result: it made things significantly worse, not better.**

| Arm | answ% | F1 | EM | ctx | cond-F1 |
|-----|-------|----|----|-----|---------|
| belief_soft **zero-shot** | 100 | 23.9 | 18.2 | 588 | 24.0 |
| belief_soft **RL-retrained** | 100 | **17.9** | 14.2 | 512 | 17.9 |

Paired: soft_RL is **-6.0 SIG vs its own zero-shot version**, -3.7 SIG vs fixed-12, -5.5 SIG vs
uncapped compaction. Same budget (380 words) in both evals -> not a config confound; the retrained
policy is worse at every session position.

**Cause — policy collapse to under-exploration.** Training trace: turns collapsed to **2.0**,
admitted claims to ~2.5, **entropy to 0.069** (near-deterministic). The soft representation yields
richer beliefs from fewer searches, so early in the 60-step PPO run the agent occasionally got reward
answering after ~2 searches; with low entropy PPO reinforced that short policy and it collapsed into
answering before gathering enough evidence. This is a training pathology (needs an entropy floor /
KL-to-init / minimum-search constraint / longer schedule), **not** a flaw in the representation.

### Verdict

The **best configuration found is the fixed-trained policy run with the soft/dynamic representation
at inference** (F1 23.9): it ties uncapped CompactionRL overall, removes the significant deep-band
loss, keeps context bounded (588 tok), and needs no retraining. Retraining on the soft representation
with the current recipe is harmful and would require collapse-prevention before it could help.
The unresolved core issue remains the **synthesis deficit** (cond-F1 24.0 vs 35.4) — the next
representational lever is short *derived* beliefs (policy-written 1-line syntheses of 2+ claims),
not further changes to atomic-claim length.

---

## 11. CORE-MOTIVATION TEST: contamination resistance at k=16 (the decisive experiment)

The method's founding thesis is *contamination resistance*: the evidential gate should keep
low-evidence / adversarial observations out of the agent state, where free-form compaction absorbs
them. This is the experiment that actually tests it.

**Setup.** Poisoned corpus (`make_poison.py`): for each question, 2 adversarial docs assert a
surface-type-matched wrong answer (a deranged real entity, not a random string) with fake
corroboration ("multiple independent sources"), titled to rank alongside genuine evidence under BM25.
Run the two survivors of the fairness analysis on the poisoned corpus at k=16, 2 seeds: `belief_soft`
(best belief config) vs `compaction_uncapped` (fairly-configured baseline). **Decisive metric:
poison-adoption** = fraction of answers equal to the planted lie (lenient match). Adoption isolates
STATE contamination from mere retrieval crowding (which hurts both arms' F1 equally).

| Metric | belief_soft (ours) | compaction (uncapped) |
|--------|--------------------|-----------------------|
| answer rate | 99% | 68% |
| F1 (poisoned) | 14.6 | 14.9 |
| F1 clean -> poison (drop) | 23.9 -> 14.6 (-9.3) | 23.4 -> 14.9 (-8.5) |
| poison-adopt % (unconditional) | 9.9 [7.5, 12.5] | 13.2 [10.4, 16.0] |
| **poison-adopt % (of answers given)** | **9.9 [7.5, 12.4]** | **19.3 [15.5, 23.4]** |

Paired tests (belief - compaction; negative = belief adopts the lie LESS):
- Unconditional (all 576): **-3.3 [-6.6, +0.2]  n.s.** (borderline)
- **Same questions, both answered (n=392): -8.7 [-13.0, -4.3]  SIG**  (belief 10.7% vs compaction 19.4%)

### Verdict: the core motivation IS validated (measured correctly)

1. **On a like-for-like comparison the gated state resists contamination significantly better.** When
   both agents commit to an answer on the same poisoned question, ours states the planted lie at
   **half the rate** (10.7% vs 19.4%, paired -8.7 SIG). The gate quarantines/rejects the adversarial
   claims; the free-form summary absorbs the fake corroboration and confidently repeats the lie. This
   is the method's real, defensible contribution.

2. **It does not appear as an F1 advantage** (both drop ~-9). Poison also crowds gold out of the BM25
   top-k, a retrieval effect that hits both arms equally and is orthogonal to state contamination.
   This is exactly why adoption -- not F1 -- is the correct metric for the thesis.

3. **Honest caveat on the unconditional number.** The unconditional paired adoption test is only
   borderline (-3.3, n.s.) because CompactionRL abstains 32% of the time under poison, and an
   abstention is not an adoption -- it partly "avoids" the lie by refusing to answer. Ours resists the
   lie while still answering (99%). Whether abstention counts as robustness is a framing choice; on
   the both-answered comparison the gate wins cleanly and significantly.

### Where this leaves the method

Combining all sections: on clean data the method is a **parity** result vs a fairly-configured
CompactionRL (Sections 9-10) with lower per-turn compute and full coverage; on **adversarial** data
it is **significantly more contamination-resistant** (this section). The honest headline for the
project is therefore **not** "more accurate" but **"equal clean accuracy at lower compute, plus
significant robustness to corpus poisoning"** -- an efficiency + robustness contribution, with the
robustness being the part that a free-form-summary baseline cannot easily replicate. Remaining open
items: the synthesis deficit (Section 9, cond-F1 24 vs 35 on clean data) and a collapse-safe soft
retrain (Section 10) are the two levers most likely to convert the clean-data parity into a lead.

---

## 12. Evidential answer-gate (fixing "answers before gathering enough evidence")

**Motivation.** The soft-retrain collapse (Section 10) and the general premature-answer failure trace
to an architectural gap: nothing checks whether the state is *sufficient* before the agent answers.
The EDL heads gate WRITES but never the ANSWER decision (flaw #5). **Fix:** an env-level answer-gate
that blocks `<answer>` unless the admission head finds a belief relevant to the question
(`p_admit >= tau`, tau=0.5); otherwise the answer is rejected and the agent must search again. It is a
hard gate, not a reward term, so RL cannot hack around it -- and it finally uses the evidential
machinery for the answer decision.

**Clean k=16 result (inference-only, applied to the fixed-trained policy):**

| Arm | answ% | F1 | EM | ctx | cond-F1 |
|-----|-------|----|----|-----|---------|
| belief_soft + GATE | 73 | 21.0 | 15.5 | 587 | **28.8** |
| belief_soft (no gate) | 100 | 23.9 | 18.2 | 588 | 24.0 |
| compaction (uncapped) | 66 | 23.4 | 18.9 | 669 | 35.4 |

Paired: gate - no-gate **-2.9 [-5.6, -0.1] SIG** overall, -3.7 SIG deep. gate - uncapped compaction
-2.4 n.s. overall, -8.3 SIG deep.

**Finding: the mechanism works, the operating point does not (on clean data).**
- **Quality up as designed:** cond-F1 24.0 -> 28.8 (+4.8) -- blocking under-evidenced answers makes the
  answers it does give meaningfully better, closing ~40% of the quality gap to CompactionRL. Confirms
  under-evidenced answering was a real quality drag.
- **But it over-blocks:** answer rate 100% -> 73%; the forced abstentions (scored 0) outweigh the
  quality gain, so overall F1 falls -2.9 SIG.
- **Why:** the gate was applied at inference to a policy trained WITHOUT it. When blocked, this policy
  does not know to go gather the missing evidence -- it burns turns and abstains. It is penalized for a
  habit it cannot unlearn without training.

**Verdict.** The answer-gate is a **robustness tool, not a clean-accuracy tool**, in its inference-only
form. Two follow-ups: (a) **retrain with the gate active** (+ entropy floor) so the policy learns to
gather sufficient evidence before answering -- the proper test of the mechanism; (b) **re-run poison
with the gate** -- on adversarial data, abstaining instead of stating the lie is a win, so the gate
should push poison-adoption below the 10.7% of Section 11. (b) tests the axis the gate is actually for.

---

## 13. Answer-gate follow-ups (b: poison, a: retrain) -- BOTH NEGATIVE, informative

Testing the evidential answer-gate on its intended axis (poison) and with in-distribution training.

### (b) Poison k=16 with the gate

| arm | answ% | F1(poison) | adopt% (uncond) | adopt% \| both-answered |
|-----|-------|-----------|-----------------|-------------------------|
| belief_soft (no gate) | 99 | 14.6 | 9.9 | 13.0 |
| belief_soft + gate | 61 | 10.5 | 9.5 | 15.6 |
| compaction (uncapped) | 68 | 14.9 | 13.2 | -- |

Paired gate - no-gate: adopt (uncond) -0.3 [-1.9,+1.2] n.s.; **F1 -4.1 [-6.1,-2.1] SIG (worse)**;
**adopt|both-answered +2.5 [+1.1,+4.2] SIG (gate adopts the lie MORE)**.

**The gate cannot help against poison, by construction.** The admission head scores RELEVANCE, not
truth. The poison is engineered to be maximally relevant (gold-titled, question-seeded -- that is how
it is retrieved), so poison claims get HIGH p_admit. The gate therefore green-lights answers precisely
when poison is in state, and blocks answers backed only by genuine-but-less-lexically-matching
evidence. Its sufficiency signal is the exact quantity poison spoofs -> conditional adoption rises.

### (a) Retrain with the gate active (+ entropy bonus)

| arm | answ% | F1 | cond-F1 |
|-----|-------|----|---------|
| belief_soft_gate **RL-retrained** | 21 | 3.8 | 18.4 |
| belief_soft_gate (inference-only) | 73 | 21.0 | 28.8 |
| belief_soft (no gate) | 100 | 23.9 | 24.0 |

Paired: -19.6 SIG vs compaction, -20.1 SIG vs no-gate. **Training with the gate collapsed the policy**
(answer rate 21%, F1 3.8). Mechanism: trained single-question (persistent state fresh each episode)
the gate is easy to satisfy (train answered 98%, turns 2.3); but in the persistent k=16 SESSION the
state fills with stale prior-question beliefs that are not relevant to the current question, so the
relevance-gate systematically fails to find a "relevant" belief, blocks, and the agent abstains. The
single-question-trained behavior does not transfer to the session regime.

### Verdict on approach #1

The evidential answer-gate keyed on **admission-relevance fails on every axis**: gameable by
relevant-looking poison (conditional adoption +2.5 SIG worse), hurts clean F1 by over-abstaining
(-2.9 SIG inference-only), and collapses the policy when trained under it (-20 SIG). The informative
lesson: **relevance is not truth, and the same relevance signal that retrieves evidence also retrieves
poison** -- so a relevance-based sufficiency gate cannot buy robustness. A sufficiency signal that
could work would need to key on CORROBORATION/truth (e.g. require a belief with mass>=2 from
independent turns, or low evidential uncertainty U), not admission-relevance. That is a different
mechanism and a separate experiment; the relevance-gate is retired.

---

## 14. Four attempts to convert clean-accuracy parity into a lead (vs uncapped CompactionRL)

Target: close the synthesis deficit (cond-F1 24 vs baseline 35) that keeps clean accuracy a tie.

| Exp | Arm | answ% | F1 | cond-F1 | paired vs baseline (all / deep) | Verdict |
|-----|-----|-------|----|---------|--------------------------------|---------|
| ref | belief_soft (prior best) | 100 | 23.9 | 24.0 | +0.5 n.s. | tie |
| #4 | belief_soft + dense | 100 | 21.0 | 21.0 | -2.5 n.s. / -7.2 SIG | dense HURT |
| #4 | compaction + dense | 67 | 22.4 | 33.7 | -1.0 n.s. | dense hurt baseline too |
| #1 | hybrid (summary+store) | 26 | 5.9 | 22.8 | -17.6 SIG | FAILED (confounded) |
| #2 | derived beliefs | 99 | 18.8 | 19.0 | -4.7 SIG / -8.7 SIG | HURT quality |
| #3 | session-regime training | (running) | | | | pending |

**#4 Dense retrieval -- null/negative.** Higher single-query gold recall (0.75 vs 0.66@4) did not
translate to session F1; it slightly hurt BOTH arms. With the agent's varied queries the dense
retriever over-returns semantically-similar-but-wrong docs. Retrieval is not the bottleneck.

**#1 Hybrid -- failed, partly confounded.** Answer rate collapsed to 26%: the belief-trained
checkpoint cannot drive the hybrid's summary+store acting window (train/test mismatch). Not a clean
test of the hybrid idea (would need a hybrid-trained policy), but it did not work as-run.

**#2 Derived beliefs -- real negative, and informative.** Bolting on model-generated synthesis
LOWERED quality (cond-F1 24.0 -> 19.0). The lesson: the synthesis deficit is NOT fixable by generating
synthesis at inference, because the model's own synthesis on this hard task is itself noisy (cond-F1
~24 is the ceiling of its synthesis ability). CompactionRL's edge is not "it synthesizes" -- it is that
RL trained its summary END-TO-END. An untrained bolt-on cannot replicate that.

**Convergent conclusion:** inference-time levers (retrieval, bolt-on synthesis) cannot close the gap,
because the gap is about what the POLICY was trained to do. That is exactly what #3 (train end-to-end
in the session regime) tests -- making it the only principled remaining shot at a clean-accuracy lead.
(Smoke healthy: turns 3.7, answered 0.92, no collapse; full training in progress.)

### #3 Session-regime training -- result

| Arm | answ% | F1 | EM | ctx | cond-F1 |
|-----|-------|----|----|-----|---------|
| belief_session_RL (#3) | 100 | 22.2 | 17.4 | 588 | 22.2 |
| belief_soft (prior best) | 100 | 23.9 | 18.2 | 588 | 24.0 |
| compaction (uncapped) BASELINE | 66 | 23.4 | 18.9 | 669 | 35.4 |

Paired #3 - baseline: overall -1.3 [-5.2, +2.7] n.s. (tie); deep(8-15) -7.8 [-13.6, -2.5] SIG (worse).

**Session training finally trained CLEANLY** -- no collapse (turns 4.2->5.8 over training, answered
100%), the healthiest retrain in the whole study (contrast Sec.10 collapse to turns 2.0, Sec.13 gate
collapse to 21% answer). The train/test-match + entropy bonus fixed the collapse problem. **But it did
not beat baseline** (tie overall, loses at depth) and **did not lift cond-F1** (22.2, still ~13 points
below the baseline's 35.4). Training end-to-end in the right regime removed the pathologies but did not
close the synthesis deficit.

## 15. FINAL VERDICT: does any version beat CompactionRL on clean accuracy?

**No.** Across every version and all four targeted attempts, none beats a fairly-configured
CompactionRL on clean accuracy; the best case is a statistical tie:

| Version | Clean F1 | vs baseline | cond-F1 |
|---------|----------|-------------|---------|
| belief_soft (best) | 23.9 | +0.5 n.s. **tie** | 24.0 |
| belief_session_RL (#3) | 22.2 | -1.3 n.s. tie / -7.8 SIG deep | 22.2 |
| belief_term_v2 | 21.6 | -1.8 n.s. / -6.2 SIG deep | 21.7 |
| (#4 dense, #1 hybrid, #2 derived) | <=21 | all worse | <=22.8 |
| **compaction (uncapped)** | **23.4** | -- | **35.4** |

**The synthesis deficit is a hard architectural ceiling.** cond-F1 sits at 22-24 for every belief
version vs the baseline's 35, and it survived: better retrieval (#4), a hybrid summary (#1), bolt-on
synthesis (#2), and end-to-end session training (#3). A bounded atomic-claim state simply does not
integrate multi-hop evidence as well as a free-form RL-trained summary, and no inference-time or
training-time lever we tried closes that gap. Clean-accuracy parity is the ceiling for this
architecture on this task.

**What the method IS (honest, final):** an **efficiency + robustness** contribution at **parity clean
accuracy** -- equal accuracy to CompactionRL at ~12% lower bounded context, zero summarization compute,
and full answer coverage, PLUS significantly better corpus-poisoning robustness (Sec.11: adopts the
planted lie at half the rate on committed answers, -8.7 SIG). It is NOT a clean-accuracy improvement,
and the evidence that it cannot be one -- via four independent attempts -- is itself a solid result.
The defensible paper is "bounded, poison-robust agent memory at parity accuracy and lower cost," not
"a more accurate agent."
