# Provenance-Corrected Evidential Verification for Agent Traces

## Motivation

Modern agentic systems increasingly rely on long, multi-step traces involving retrieval, tools, memory, intermediate reasoning, and generated explanations. A verifier for such systems must decide not only whether the final answer is correct, but whether the evidence used to support that answer is relevant, sufficient, independent, grounded, and non-conflicting.

A central failure mode in these traces is **evidence inflation**. Agent traces often contain many artifacts that appear to provide separate support but are actually dependent copies or derivatives of the same underlying information. For example, a retrieved passage may be split into multiple chunks, summarized into memory, reused as an intermediate claim, cited in the final answer, and then counted again by a verifier as if each item were independent evidence. This can make the verifier falsely confident.

This problem is especially important for long-horizon agents. As traces grow, evidence is repeatedly retrieved, transformed, stored, summarized, and reused. Naively aggregating evidence over these traces can reduce uncertainty for the wrong reason: not because the agent found more independent support, but because the same information appeared multiple times.

Recent work on probabilistic verification for AI agents has also highlighted that independence assumptions are unsafe in multi-step agent trajectories. In formal security settings, repeated or correlated tool events can make standard probabilistic inference misestimate risk when dependencies are ignored. Our work studies an analogous problem for learned evidential verification: how dependent evidence artifacts inflate confidence in factual, tool-use, retrieval, memory, and explanation verification.

## Project Overview

We propose **Provenance-Corrected Evidential Verification**, a framework for auditing agent traces by modeling how evidence should accumulate under dependency, duplication, derivation, and conflict.

The project centers on a target-specific evidence graph. Given a target such as a final answer claim, memory write, tool result, explanation span, or proposed agent action, the system gathers the relevant trace artifacts and represents them as a typed provenance graph. Evidence nodes may include retrieved passages, tool outputs, memory entries, intermediate claims, citations, observations, and generated explanation spans. Edges capture relations such as `supports`, `refutes`, `grounds`, `same_source`, `derived_from`, `summarized_into`, `tool_result_reuse`, and `memory_reuse`.

The verifier then estimates local evidence from each node, detects dependencies among evidence nodes, groups dependent evidence into effective evidence communities, and performs provenance-corrected evidential fusion. The output is a structured verification certificate that reports both raw and corrected uncertainty, diagnoses evidence inflation, preserves independent conflict, and recommends an intervention such as retrieving an independent source, blocking a memory write, validating a tool result, reporting conflict, revising an answer, or accepting the output.

## Key Contributions

### 1. Evidence Inflation as a Failure Mode in Agent Verification

We identify and formalize **evidence inflation** as a failure mode in long-horizon agent trace verification. Evidence inflation occurs when duplicate, derivative, or same-source artifacts are aggregated as independent support, causing the verifier’s confidence to increase without a real increase in independent evidence.

We define evaluation criteria for this failure mode, including copy-invariance error, evidence-inflation slope, effective independent evidence count error, and calibration under dependency shift.

### 2. Provenance-Corrected Evidential Fusion

We introduce a provenance-corrected fusion mechanism for evidential verification. Local evidential heads estimate evidence contributed by individual trace artifacts. A dependency estimator then computes pairwise dependence among evidence nodes using provenance, semantic similarity, source metadata, tool lineage, memory lineage, temporal structure, and stance.

Instead of naively summing evidence as if each artifact were independent, the fusion layer discounts evidence according to dependency structure. Duplicate and derivative evidence contributes less to total evidential mass, while genuinely independent evidence is allowed to increase confidence.

### 3. Conflict-Aware Evidence Accumulation

We introduce a conflict-aware fusion mechanism that preserves rare but independent contradictory evidence. This is necessary because dependency correction should not simply suppress all similar evidence. If repeated support comes from the same source but one independent source refutes the claim, the verifier should not average the conflict away or let duplicate support dominate.

The method distinguishes duplicate support, independent corroboration, derivative summaries, and independent contradiction. This allows the verifier to separate “more copies of the same evidence” from “more independent evidence.”

### 4. Dependency Stress Benchmark for Agent Traces

We construct a dependency stress benchmark by perturbing agent traces with controlled evidence-dependence patterns. The benchmark includes exact duplicate evidence, paraphrased duplicates, same-source chunking, memory-derived summaries, tool-result reuse, intermediate-claim reuse, missing evidence, stale memory, and independent conflicting evidence.

The benchmark evaluates whether a verifier can reason about evidence dependence rather than merely predict final correctness. It also tests whether the verifier can choose useful interventions, such as deduplicating evidence, retrieving an independent source, blocking unsupported memory writes, or reporting conflict.

## Brief Method

Our method operates in five stages.

First, raw traces from retrieval, tool-use, web-agent, memory, and factual verification workflows are converted into a canonical target-centered provenance graph. The model does not receive dataset or workflow identity as input, preserving workflow-agnostic evaluation.

Second, each evidence node is encoded using a frozen language or multimodal encoder plus lightweight trainable projection layers. The local evidential scorer outputs a vector of evidence for target-specific states. For factual claims, these states may be `support`, `refute`, `insufficient`, and `conflict`. For tool results or memory writes, analogous states may correspond to `valid`, `invalid`, `under-evidenced`, and `stale/conflicting`.

Third, a dependency estimator predicts whether pairs of evidence nodes are independent, duplicated, same-source, derivative, memory-derived, tool-result-derived, or independently conflicting. Semantic similarity is used as one signal, but not the only signal, because semantically similar evidence may be independent corroboration, while semantically different evidence may still be derivative.

Fourth, the system builds provenance communities representing effective independent evidence units. Evidential fusion is then performed at the community level or through dependency-weighted evidence aggregation. Naive fusion has the form:

```text
alpha_raw = 1 + sum_i evidence_i
```

while provenance-corrected fusion uses:

```text
alpha_corrected = 1 + sum_i weight_i * evidence_i
```

where each weight reflects how novel or independent the evidence node is relative to previously counted evidence.

Fifth, the verifier outputs a structured certificate containing raw evidence mass, corrected evidence mass, effective independent evidence count, conflict status, uncertainty mode, and recommended intervention.

## Expected Impact

The project reframes agent verification around a core question:

> Does the agent have more independent evidence, or merely more copies of the same evidence?

This distinction is crucial for long-horizon agents, where retrieval, tool use, memory, and reasoning can repeatedly transform the same information into multiple apparent evidence artifacts. By correcting evidential mass using provenance structure, the verifier can reduce false confidence, preserve independent conflict, improve calibration under dependency shift, and support better runtime interventions.

In practical terms, the method can also reduce memory and context usage by compressing duplicate and derivative evidence into provenance communities while preserving independent disagreement. The resulting system does not merely judge whether an agent is correct; it audits whether the evidence that made the agent confident is actually independent.
