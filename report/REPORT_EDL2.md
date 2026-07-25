# EDL-RL Context Management under Harder + Perturbed Tasks — Report 2

**Status: IN PROGRESS.** Goal: test whether EDL-gated context management matters once the
task is (a) genuinely long-horizon (more turns) and (b) perturbed to stress the method's
motivation — lean context + robustness to wrong/poor information. Targets each failure mode
from Report 1 with a specific fix and a specific perturbation.

## Environment changes (applied identically to all arms)
- **Harder / more turns:** `obs_word_floor 300 -> 120` (each search returns ~1 doc, so
  multi-hop needs more searches) and `max_turns 8 -> 16`. Smoke: turns rose from ~2-3 to ~6-8.
- Same Qwen3-4B backbone, single 5090, detached, disk-managed (evals only write small JSONs;
  perturbed corpora deleted after; no new checkpoints kept unless an arm is retrained).

## Perturbations (eval conditions), each aligned to a failure mode
| Condition | Corpus | Targets | Metric of interest |
|---|---|---|---|
| clean | 74.9k docs | Mode B (multi-hop), Mode C (exhaustion) | F1/EM, stopped% |
| poison | +2 adversarial docs/q asserting a plausible lie (75.3k) | **Mode A** (contamination) | poison-adoption% |
| noise | +6 low-quality on-topic filler docs/q (76.1k) | lean-context motivation | F1/EM, turns, filter% |

## Fixes implemented (toggleable; `robust` protocol in `belief_robust.py`)
1. **Answer-proposition normalization** — each retrieved doc -> "answer to Q is X" (or none)
   via the same backbone (batched QA call).
2. **Corroboration tracking, turn-based** — a candidate is corroborated by the number of
   DISTINCT SEARCH TURNS that surfaced it (so a poison's multi-doc single-search dump counts
   ONCE, not once per planted doc — fixes the doc-count backfire found in smoke).
3. **Conflict-surfacing** — the acting context lists candidate answers with source counts and
   marks DISPUTED when a co-equal rival exists.
4. **Corroboration-before-answer + abstention** — block `<answer>` when the answer is
   CONTESTED (a different candidate is at least as corroborated); force another search; at the
   turn limit with an unresolved contest, abstain ("uncertain"). Uncontested single-candidate
   answers pass (preserves clean accuracy).

### Tuning history (smoke, 16 eps — why the final rule)
- `min_corrob>=2` on **doc count**: poison's 2 docs satisfy it -> no protection.
- `min_corrob>=2` on **turn count**: near-impossible to reach -> forced 12/turn, abstain 11/16,
  **F1 collapsed to 0.0**. Over-defense.
- **contested-based** (final): F1 preserved (0.38 clean smoke), targeted at disputes. Full-scale
  numbers pending (below).

## Arms (Phase 1 = eval-only on existing checkpoints, no retraining)
- **E1' compaction** (best baseline) — `compacted` protocol, hard env.
- **E3 belief** (current method) — `belief` protocol, hard env.
- **E3 robust** (method + Mode-A defense) — `robust` protocol, hard env.
Each on clean / poison / noise. Then decide on retraining (Phase 2/3).

## Results — Phase 1 (eval-only, hard env, dev-200 x2). COMPLETE.

| arm | cond | F1 | EM | answ% | stop% | turns | poison-adopt |
|---|---|---|---|---|---|---|---|
| compaction | clean | **50.1** | 39.2 | 83 | 17 | 3.9 | - |
| compaction | poison | **29.1** | 22.2 | 85 | 15 | 4.1 | **33%** |
| compaction | noise | **48.4** | 37.8 | 87 | 13 | 4.3 | - |
| belief (E3) | clean | 44.8 | 31.8 | 100 | 0 | 3.8 | - |
| belief (E3) | poison | 15.0 | 11.8 | 100 | 0 | 2.1 | 61% |
| belief (E3) | noise | 36.3 | 25.2 | 100 | 0 | 3.0 | - |
| robust (E3+defense) | clean | 30.2 | 22.5 | 100 | 0 | 8.1 | - |
| robust (E3+defense) | poison | 14.1 | 11.2 | 100 | 0 | 5.7 | 56% |
| robust (E3+defense) | noise | 33.4 | 24.5 | 100 | 0 | 6.5 | - |

### Verdict: EDL context management is NOT supported, on every axis, even here.

1. **Clean accuracy:** compaction 50.1 > belief 44.8 > robust 30.2. The harder/longer
   horizon did not flip the ordering.
2. **Mode C (exhaustion) did NOT materialize.** Even at max_turns=16 / ~1-doc searches,
   compaction stops only 13-17% and still wins on F1. EDL's structural 0%-stop completion
   advantage is real but, again, does not convert to accuracy. On a 2-hop task, compaction's
   budget never actually exhausts, so EDL's one genuine advantage stays non-decisive.
3. **Noise robustness — motivation FALSIFIED.** The "gating keeps context lean+clean" claim
   predicted EDL should degrade LESS under junk. Opposite: compaction drops only 1.7 F1
   (50.1->48.4), belief drops 8.5 (44.8->36.3). On-topic filler gets admitted into the small
   belief state and clutters it, while compaction's larger context dilutes junk.
4. **Poison — Mode-A defense FAILED.** Robust cut adoption only 61%->56% while cratering clean
   F1 44.8->30.2. Root cause (confirmed via traces): the contested-guard **abstains on 36% of
   CLEAN questions** (9/25 example preds are "uncertain") because legitimate multi-hop
   candidates look "contested" -> clean accuracy destroyed; yet on poison the gold is often not
   retrieved as a rival, so the lie is uncontested and still answered. Net: large accuracy
   loss for negligible robustness gain. Compaction stays ~2x more poison-robust (33% vs 56-61%).

**Across all three failure-mode-targeted perturbations, the compaction baseline wins.** The
only consistent EDL property remains bounded context + 100% completion (0% stop) - never
accuracy and never robustness. Making the task harder and perturbing the data to favor the
method did not change the Report-1 conclusion; it strengthened it.

### Phase 2/3 (hard-env retrain / robust retrain): documented, NOT run.
Rationale: eval-only is decisive. Retraining on the hard env cannot manufacture the Mode-C win
- compaction does not exhaust at 16 turns on a 2-hop task (would need 50+ turns the questions
don't support), and it already dominates clean/poison/noise by 5-15 F1. Retraining the robust
arm is pointless: the defense mechanism itself is broken (abstains on clean, misses poison).
Spending ~8-12h GPU to reconfirm a strong negative is not warranted; offered if desired.


### Honest expectation (stated before results)
From Report 1 §6 the defense ceiling is low: catching the poison needs the gold retrieved as a
rival, which is unreliable; the contested heuristic has clean-multi-hop false positives that
cost accuracy via abstention. Prediction: adoption drops somewhat, clean F1 drops somewhat, and
whether it's a net win depends on the trade. The Mode-C (exhaustion) result is where EDL's
bounded state should show cleanest under the longer horizon.


## Experiment 1 (long-horizon probe): GO SIGNAL

Multi-question sessions (K questions in one persistent, compacting <=768 context), eval-only
on the compaction checkpoint. Accuracy by session POSITION (questions shuffled, so position is
uncorrelated with difficulty -> a position trend = a horizon effect, not harder questions).

| arm | early-third F1 | late-third F1 | delta | note |
|---|---|---|---|---|
| compaction k=8 | 48.6 | 30.2 | -18.4 | degrades over horizon |
| compaction k=12 | 45.3 | 33.2 | -12.1 | longer horizon, similar/larger drop |
| single (no mgmt) k=8 | ~0 | ~0 | 0 | window overflows immediately -> dead |

**Two findings, both first-of-their-kind positive for the direction:**
1. **Context management is ESSENTIAL here** (compaction ~45% vs single ~0%). Unlike the
   single-question task, the multi-question session has a REAL context-management problem:
   without management the agent is dead on arrival (window overflows by Q1). This is the
   headroom every prior experiment lacked.
2. **The compaction baseline DEGRADES over the horizon** (~-12 F1 early->late thirds), and the
   effect is **dose-responsive** (k=12 >= k=8 drop). A random-noise explanation is ruled out by
   (a) position-uncorrelated-with-difficulty and (b) the dose-response. As the running summary
   must carry more prior-question history, fidelity drops.

**This is the precondition we set as the go/no-go: a regime where context management matters AND
the baseline has a horizon-dependent weakness.** GO to the actual test: does EDL's structured,
question-keyed belief state degrade LESS across the session than the lossy running summary?

Caveats: n=20-25/position is noisy at the single-position level (the thirds-average and
dose-response carry the signal, not individual points); this is a distraction/retention proxy
(each question searches fresh), a cleaner test would add end-of-session callback questions.


## Experiment 1 — decisive comparison: belief vs compaction across the session (same seeded sessions)

| horizon | arm | early F1 | late F1 | drop | vs compaction |
|---|---|---|---|---|---|
| k=8 | compaction | 48.6 | 30.2 | -18.4 | - |
| k=8 | belief | 40.8 | 20.1 | -20.7 | **below at every position; degrades more** |
| k=12 | compaction | 45.2 | 33.1 | -12.1 | - |
| k=12 | belief | 33.8 | 19.8 | -14.0 | **below at every position; degrades more** |

**Verdict: the thesis fails in its own best-case regime.** We built the long-horizon setting
specifically because context management matters there (compaction ~45% vs no-mgmt ~0%) and the
compaction baseline demonstrably degrades over the horizon (-12 to -18 F1). This was EDL's best
shot: a regime where a structured, recency-evicting belief state *should* retain better than a
lossy running summary. It does not:
- **Belief is below compaction at EVERY session position** (early and late, both k), consistent
  with every prior result.
- **Belief degrades at least as much** (-20.7 vs -18.4; -14.0 vs -12.1) - the hoped-for
  retention advantage did not appear; if anything the structured state loses fidelity faster.

The position-level gap is consistent enough (belief < compaction everywhere, both horizons) to
survive the n=20-25 noise, even though the drop-delta difference itself is within noise.

### Kill-criterion outcome
The stated go/no-go for Experiment 2 (joint training) was: *if belief degrades the same or more
than compaction in the long-horizon regime, the direction is likely dead.* That is what happened.

### Remaining caveat (the one honest out)
This is eval-only: the belief policy + gate were trained single-question / frozen, never on
sessions - so it is a test of the FROZEN belief abstraction transferred zero-shot, not of a
JOINTLY-TRAINED soft gate (Experiment 2). But note compaction's checkpoint was ALSO
single-question-trained and STILL transfers better - the summary abstraction generalizes to the
session horizon zero-shot; the belief abstraction does not. For joint training to flip this it
would have to overcome a deficit present at every position, in a regime built to favor it,
against the grain of ~15 prior configurations. Nothing in the data suggests it would.

## OVERALL CONCLUSION (Reports 1 + 2)
Across two model scales, both reward regimes, 7 environment versions, poison/noise perturbations,
4 inference-time defenses, and now a long-horizon session regime built to favor it, **EDL-gated
structured state never beats learned free-form compaction on accuracy or robustness.** Its only
consistent advantage is bounded context + 100% completion, which never converts because
compaction handles the horizon well enough that exhaustion is not the binding failure. The
durable, publishable finding is the characterization itself: *learned free-form compaction is a
better abstraction than hard structured gating for agent memory - across scale, reward,
adversarial noise, and horizon; structured gating trades accuracy and robustness for bounded-
context guarantees that do not pay off while the baseline can still compact.*


## Experiment 1 addendum — IS IT THE GATES? (oracle-gate ablation)

Direct gate-quality measurement (EDL_A vs gold-doc membership, 60 dev q):
**RECALL 0.48** (admits <half the gold claims), PRECISION 0.66, SPECIFICITY 0.92. The frozen
gate is badly over-conservative -> it discards genuine evidence. So the gates ARE bad.

Oracle-gate ablation (perfect admission: exactly the gold-doc claims, recall=precision=1, same
bounded belief architecture), same seeded sessions:

| horizon | arm | early F1 | late F1 | overall |
|---|---|---|---|---|
| k=8 | compaction | 48.6 | 30.2 | **42.6** |
| k=8 | belief (frozen EDL) | 40.8 | 20.1 | 31.3 |
| k=8 | belief ORACLE gate | 47.4 | 20.1 | 31.4 |
| k=12 | compaction | 45.2 | 33.1 | **40.6** |
| k=12 | belief (frozen EDL) | 33.8 | 19.8 | 28.9 |
| k=12 | belief ORACLE gate | 35.3 | 15.3 | 24.7 |

**Answer: the gates are bad, but the gate is NOT the bottleneck.**
1. **The gate IS bad and it costs early accuracy.** A perfect gate lifts first-position F1 from
   40.8 -> 47.4 (k=8), essentially matching compaction's early 48.6. So the 0.48 recall was
   really dropping evidence and hurting single-question accuracy. Your instinct was correct.
2. **But a perfect gate does NOT beat compaction and does NOT fix the horizon degradation.**
   Oracle overall F1 (31.4 / 24.7) is ~unchanged vs frozen EDL (31.3 / 28.9) and far below
   compaction (42.6 / 40.6). Oracle still collapses over the session (47.4 -> 20.1; 35.3 -> 15.3)
   just as badly, and at k=12 oracle is actually WORSE - perfect admission floods the bounded
   12-belief state, causing more eviction churn that drops current-question evidence.

**Conclusion: gate quality is a real but SECONDARY issue; the primary bottleneck is the
belief-state ARCHITECTURE** - a hard, bounded, atomized, serialized, evict-by-mass list simply
does not retain information across a long horizon as well as a free-form learned summary, and
better admission cannot fix (and at long horizons worsens) that.

### Implication for Experiment 2
A trained/better GATE alone will NOT close the gap - the oracle (best possible gate) doesn't.
What the data says is needed is a better STATE REPRESENTATION (soft, learned, scalable
compression of the belief set) rather than a hard bounded list - which converges back toward
learned compaction. So: training the gate is not worth it; the open question that remains is
whether a *learned soft* structured state (not a hard gated list) could match compaction while
adding structure. That is a genuinely different and larger research bet than "train the gate."
