Below is the updated plan for the **crisper pivot**:

> **Provenance-corrected evidential verification for long-horizon agent traces.**
> The core question is no longer just “is the agent answer correct?” It is: **did the verifier become confident because it saw independent evidence, or because the same evidence was duplicated, summarized, stored in memory, reused, and counted again like a little confidence laundering scheme?**

---

# 1. Core project in one sentence

We train a verifier that takes a **target-centered evidence/provenance graph** from an agent trace and outputs **raw vs provenance-corrected evidential uncertainty**, diagnosing duplicate, derivative, same-source, memory-derived, and conflicting evidence before recommending an intervention.

---

# 2. Detailed model input

The input is not the whole raw trace dumped into a language model like a landfill with token IDs. The input is a **target-centered evidence dependence graph**.

## 2.1 Input object

| Input component           | Description                                                                 | Example                                                               |
| ------------------------- | --------------------------------------------------------------------------- | --------------------------------------------------------------------- |
| `target`                  | The claim, tool result, memory write, answer span, or action being verified | “The policy reduced unemployment by 50%.”                             |
| `trace_prefix`            | Agent trace up to the current verification point                            | Steps 1–37                                                            |
| `evidence_nodes`          | Candidate evidence artifacts relevant to the target                         | Retrieved chunks, tool outputs, memory writes, intermediate claims    |
| `provenance_edges`        | Dependency relations between evidence nodes                                 | `same_source`, `derived_from`, `summarized_into`, `memory_reuse`      |
| `candidate_support_edges` | Evidence-to-target relations                                                | `supports`, `refutes`, `grounds`, `contradicts`, `insufficient_for`   |
| `node_type`               | Canonical node role                                                         | `RetrievedEvidence`, `ToolResult`, `MemoryWrite`, `IntermediateClaim` |
| `modality`                | Artifact type                                                               | text, tool, GUI, image, audio, video                                  |
| `metadata`                | Safe structured features                                                    | source ID, chunk ID, retrieval query ID, timestamp, parent node ID    |
| `label_masks`             | Training-time mask                                                          | Which losses apply                                                    |
| `labels`                  | Training only                                                               | dependency type, verdict, action, sufficiency, etc.                   |

The model should **not** receive `source_dataset` or `workflow_family` as features. Store them for evaluation and splits, but hide them from the forward pass. Otherwise the model learns dataset shortcuts, which is basically cheating with a YAML file.

---

## 2.2 Example input

```json
{
  "target": {
    "target_id": "claim_1",
    "target_type": "FinalAnswerClaim",
    "content": "The policy reduced unemployment by 50 percent."
  },
  "trace_prefix": {
    "step_range": [0, 24]
  },
  "evidence_nodes": [
    {
      "node_id": "e1",
      "node_type": "RetrievedEvidence",
      "modality": "text",
      "content": "The unemployment rate decreased from 8.0% to 6.5%.",
      "metadata": {
        "source_id": "stats_office_2022",
        "document_id": "doc_A",
        "chunk_id": "chunk_4",
        "retrieval_query_id": "q1"
      }
    },
    {
      "node_id": "e2",
      "node_type": "MemoryWrite",
      "modality": "text",
      "content": "The source says unemployment decreased after the policy.",
      "metadata": {
        "derived_from": ["e1"],
        "memory_id": "mem_7"
      }
    },
    {
      "node_id": "e3",
      "node_type": "RetrievedEvidence",
      "modality": "text",
      "content": "A separate report states the claimed 50% reduction is unsupported.",
      "metadata": {
        "source_id": "independent_report_B",
        "document_id": "doc_B",
        "chunk_id": "chunk_2",
        "retrieval_query_id": "q2"
      }
    }
  ],
  "provenance_edges": [
    {
      "source": "e1",
      "target": "e2",
      "edge_type": "derived_from"
    },
    {
      "source": "e1",
      "target": "e2",
      "edge_type": "summarized_into"
    }
  ],
  "candidate_support_edges": [
    {
      "source": "e1",
      "target": "claim_1",
      "edge_type": "refutes"
    },
    {
      "source": "e2",
      "target": "claim_1",
      "edge_type": "supports_weakly"
    },
    {
      "source": "e3",
      "target": "claim_1",
      "edge_type": "refutes"
    }
  ]
}
```

---

# 3. Detailed model output

The model outputs a **provenance-corrected verification certificate**.

## 3.1 Output fields

| Output                                 | Meaning                                                                      |
| -------------------------------------- | ---------------------------------------------------------------------------- |
| `local_evidence`                       | Per-node evidence vectors before dependency correction                       |
| `dependency_matrix`                    | Pairwise evidence-dependence scores                                          |
| `dependency_types`                     | Duplicate, same-source, derivative, memory reuse, independent conflict, etc. |
| `evidence_communities`                 | Clusters of dependent evidence nodes                                         |
| `raw_fusion`                           | Naïve EDL aggregation assuming independence                                  |
| `corrected_fusion`                     | Provenance-corrected aggregation                                             |
| `inflation_gap`                        | Difference between raw and corrected evidence concentration                  |
| `effective_independent_evidence_count` | Estimated number of independent evidence units                               |
| `conflict_status`                      | Whether independent support/refute communities exist                         |
| `uncertainty_mode`                     | Missing evidence, dependency inflation, conflict, sufficient support         |
| `recommended_action`                   | Accept, retrieve independent source, block memory, report conflict, etc.     |
| `reason_codes`                         | Structured reason labels                                                     |
| `text_output`                          | Optional reason/action text                                                  |

---

## 3.2 Example output

```json
{
  "target_id": "claim_1",
  "raw_fusion": {
    "alpha": {
      "support": 18.3,
      "refute": 9.4,
      "insufficient": 2.1,
      "conflict": 1.7
    },
    "total_evidence": 31.5,
    "vacuity": 0.13
  },
  "corrected_fusion": {
    "alpha": {
      "support": 5.2,
      "refute": 8.9,
      "insufficient": 3.6,
      "conflict": 6.1
    },
    "total_evidence": 23.8,
    "vacuity": 0.17
  },
  "dependency_diagnostics": {
    "inflation_gap": 7.7,
    "effective_independent_evidence_count": 2.1,
    "dominant_dependency_type": "memory_derived_from_retrieved_source",
    "dependent_node_groups": [["e1", "e2"]]
  },
  "verdict": {
    "prediction": "refute_or_conflict",
    "support": 0.218,
    "refute": 0.374,
    "insufficient": 0.151,
    "conflict": 0.256
  },
  "uncertainty_mode": "dependency_inflation_with_independent_refutation",
  "recommended_action": "report_conflict_or_retrieve_independent_source",
  "reason_codes": [
    "memory_derived_duplicate_discounted",
    "independent_refuting_source_present",
    "raw_confidence_inflated_by_dependent_support"
  ],
  "text_output": {
    "reason": "The trace contains support-like evidence derived from a prior retrieved source, so it should not be counted as independent support. An independent source refutes the claim, so the corrected verifier preserves refutation and conflict uncertainty.",
    "action": "Report the conflict or retrieve another independent source before accepting the answer."
  }
}
```

---

# 4. What models are we training?

## 4.1 Model modules

| Module                       | Input                               | Output                         |                                   Trainable? | Purpose                               |
| ---------------------------- | ----------------------------------- | ------------------------------ | -------------------------------------------: | ------------------------------------- |
| Dataset adapter              | Raw trace                           | Target-centered evidence graph |                                           No | Normalize heterogeneous data          |
| Node encoder                 | Evidence/tool/memory/action node    | Node embedding                 | Mostly frozen base encoder; train projection |                                       |
| Local evidential scorer      | Target + evidence node              | Local evidence vector          |                                          Yes | Estimate support/refute/etc. per node |
| Dependency estimator         | Evidence pair + provenance features | `D_ij` and dependency type     |                     Yes or hybrid rule/model |                                       |
| Community builder            | Dependency graph                    | Evidence communities           |                                     No in v1 | Group dependent evidence              |
| Provenance-corrected fusion  | Local evidence + dependency weights | Corrected EDL parameters       |                             Yes, lightweight |                                       |
| Conflict preservation module | Independent opposing communities    | Conflict mass                  |                              Yes/lightweight |                                       |
| Intervention policy          | Corrected certificate               | Action + reason codes          |                                          Yes |                                       |
| Text renderer                | Reason/action codes                 | Natural-language output        |                               Template in v1 |                                       |

---

## 4.2 Architectural novelty and citations

| Design                              | Prior inspiration                                                                                                                                                  | What is novel here                                                                               |
| ----------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------ |
| Local EDL evidence vectors          | EDL models class probabilities using Dirichlet evidence rather than only softmax confidence. ([arxiv.org](https://arxiv.org/abs/1806.01768))                       | We use local EDL evidence as trace-node evidence mass.                                           |
| Evidence fusion                     | Subjective logic studies multi-source fusion operators and maps subjective opinions to Dirichlet evidence PDFs. ([arxiv.org](https://arxiv.org/abs/1805.01388))    | We fuse agent-trace evidence under provenance dependency.                                        |
| Multi-view evidential fusion        | Trusted Multi-View Classification integrates evidence from multiple views with Dirichlet + Dempster-Shafer theory. ([arxiv.org](https://arxiv.org/abs/2102.02051)) | Our “views” are not independent modalities but trace artifacts with dependency structure.        |
| Contextual discounting              | Evidential fusion with contextual discounting discounts modality evidence before Dempster-Shafer fusion. ([arxiv.org](https://arxiv.org/abs/2206.11739))           | We discount duplicate, derivative, memory-derived, and same-source evidence.                     |
| Graph uncertainty                   | Graph Posterior Network studies uncertainty for interdependent graph nodes. ([arxiv.org](https://arxiv.org/abs/2110.14012))                                        | We apply graph uncertainty to agent evidence/provenance dependencies.                            |
| Community/coarsening                | DiffPool learns hierarchical graph clusters. ([arxiv.org](https://arxiv.org/abs/1806.08804))                                                                       | We use provenance communities as effective independent evidence units.                           |
| Oversmoothing / rare-signal washout | GCN propagation can behave like Laplacian smoothing and cause oversmoothing. ([arxiv.org](https://arxiv.org/abs/1801.07606))                                       | We prevent duplicate evidence communities from washing out rare independent conflict.            |
| Dependency-aware agent verification | The uploaded formal verification paper argues independence assumptions fail in agent trajectories and uses derivation graphs/DRO to handle correlated facts.       | We build a learned evidential analogue for evidence confidence, not formal security-policy risk. |

---

# 5. Core mathematical object

## 5.1 Naïve EDL fusion

Each evidence node (i) produces a local evidence vector:

```text
e_i = [e_support, e_refute, e_insufficient, e_conflict]
```

Naïve fusion assumes independence:

```text
alpha_raw = 1 + sum_i e_i
```

This is exactly where evidence inflation happens. Duplicate evidence increases Dirichlet concentration as if it were independent. Humanity saw copy-paste and called it epistemology.

---

## 5.2 Provenance-corrected fusion

We define pairwise evidence dependency:

```text
D_ij ∈ [0, 1]
```

where:

| `D_ij` | Meaning                           |
| -----: | --------------------------------- |
|    0.0 | independent evidence              |
|   0.25 | weakly related                    |
|    0.5 | same source family                |
|   0.75 | derivative summary / memory reuse |
|    1.0 | exact duplicate                   |

Then compute novelty weight:

```text
w_i = exp(-lambda * max_j D_ij)
```

or:

```text
w_i = 1 / (1 + sum_j D_ij)
```

Corrected fusion:

```text
alpha_corrected = 1 + sum_i w_i * e_i
```

Community version:

```text
alpha_corrected = 1 + sum_C e_C
```

where each community (C) represents one effective independent evidence unit.

---

## 5.3 Conflict-aware correction

We should not simply discount all similar evidence. Independent contradiction must be preserved.

```text
if independent support community exists
and independent refute community exists:
    increase alpha_conflict
```

This prevents:

```text
10 duplicate support chunks + 1 independent refute
```

from becoming:

```text
high confidence support
```

Correct behavior:

```text
dependency-corrected support + preserved refute/conflict
```

---

# 6. Dataset fit after the pivot

The datasets are still useful, but their roles change.

## 6.1 Dataset role table

| Dataset                           |        Still useful? | New role                                                        |
| --------------------------------- | -------------------: | --------------------------------------------------------------- |
| FEVER                             |       Yes, secondary | Local support/refute/NEI pretraining                            |
| AVeriTeC                          |      Yes, high value | Multi-source evidence, sufficiency, real-world claims           |
| RAGTruth                          |      Yes, high value | Grounding/hallucination spans and derivative answer evidence    |
| τ-bench                           | Yes, very high value | Tool-result dependency, multi-turn tool chains, policy errors   |
| WebArena                          | Yes, very high value | Long-horizon web actions, repeated observations, state evidence |
| GAIA / BrowseComp-style traces    |           Strong add | Long retrieval chains and evidence sufficiency                  |
| Memory-augmented synthetic traces |            Necessary | Direct memory-derived evidence inflation tests                  |
| VisualWebArena                    |             Optional | Multimodal screenshot/DOM evidence dependency                   |

FEVER is useful because it has 185,445 claims with Supported/Refuted/NotEnoughInfo labels and evidence sentences for supported/refuted claims. ([arxiv.org](https://arxiv.org/abs/1803.05355)) AVeriTeC is more aligned with the new direction because it has 4,568 real-world claims with QA evidence and justifications, and it was designed around evidence sufficiency and temporal leakage issues. ([arxiv.org](https://arxiv.org/abs/2305.13117)) RAGTruth contributes nearly 18,000 RAG responses with case- and word-level hallucination annotations, making it useful for grounding and derivative answer-evidence failures. ([arxiv.org](https://arxiv.org/abs/2401.00396)) τ-bench is useful because it evaluates multi-turn tool-agent-user interactions with domain APIs and final database-state checking. ([arxiv.org](https://arxiv.org/abs/2406.12045)) WebArena gives realistic long-horizon web-agent tasks across functional websites, and the original paper reports 812 tasks with GPT-4-based success far below human performance. ([arxiv.org](https://arxiv.org/abs/2307.13854))

---

## 6.2 Does the pivot require long-horizon data?

Yes. Evidence inflation is primarily a **long-horizon trace problem**.

The failure appears when information moves through the trace:

```text
retrieved source
→ chunk
→ summary
→ memory write
→ intermediate claim
→ final answer
→ explanation citation
```

Short datasets like FEVER help train the local scorer, but the main benchmark should use:

```text
RAG traces
tool-use traces
web-agent traces
memory-augmented traces
long retrieval traces
```

So the data strategy becomes:

| Tier                         | Use                                                         |
| ---------------------------- | ----------------------------------------------------------- |
| Short evidence datasets      | Local evidence scorer pretraining                           |
| RAG/AVeriTeC/RAGTruth traces | Evidence sufficiency + grounding + dependency perturbations |
| τ-bench/WebArena traces      | Long-horizon tool/action dependency                         |
| Synthetic memory traces      | Memory-derived inflation                                    |
| Human audit subset           | Calibration and final validation                            |

---

# 7. How much data do we have?

## 7.1 Raw public data

| Source   |                                         Approximate scale | Use                                     |
| -------- | --------------------------------------------------------: | --------------------------------------- |
| FEVER    |                                            185,445 claims | Local evidence scorer pretraining       |
| AVeriTeC |                                              4,568 claims | Real-world evidence and sufficiency     |
| RAGTruth |                               Nearly 18,000 RAG responses | Grounding and hallucination spans       |
| WebArena |                                       812 benchmark tasks | Long-horizon web-agent traces           |
| τ-bench  | Benchmark tasks in retail/airline tool-agent-user domains | Tool-use traces; generate multiple runs |

## 7.2 Derived data we can generate

| Derived data                       | Practical first target |
| ---------------------------------- | ---------------------: |
| Target-centered base graphs        |           5,000–10,000 |
| Exact duplicate perturbations      |          20,000–50,000 |
| Paraphrase/summary perturbations   |          10,000–30,000 |
| Memory-derived perturbations       |          10,000–30,000 |
| Same-source chunk perturbations    |          10,000–30,000 |
| Independent conflict perturbations |           5,000–15,000 |
| Tool-result reuse perturbations    |           5,000–15,000 |
| Human-audited examples             |   300–1,000 first pass |

The first experiment can be done with **2,000–5,000 base targets** and **30,000–100,000 synthetic dependency-stress examples**. Not tiny, not insane. A rare tolerable middle.

---

# 8. Training schedule

## Phase 0: Data construction

| Step                                                                       | Output                                                  |
| -------------------------------------------------------------------------- | ------------------------------------------------------- |
| Convert FEVER, AVeriTeC, RAGTruth, τ-bench, WebArena into canonical graphs | Graph JSONL                                             |
| Extract target-centered evidence subgraphs                                 | One target + relevant evidence nodes                    |
| Add provenance metadata                                                    | source IDs, parent IDs, tool result IDs, memory lineage |
| Generate perturbations                                                     | duplicates, summaries, memory reuse, conflicts          |
| Build train/dev/test dependency splits                                     | Dependency stress benchmark                             |

---

## Phase 1: Local evidential scorer pretraining

| Item    | Plan                                                       |
| ------- | ---------------------------------------------------------- |
| Input   | target + evidence node                                     |
| Output  | local evidence vector                                      |
| Data    | FEVER, AVeriTeC, RAGTruth                                  |
| Loss    | EDL classification loss                                    |
| Encoder | frozen BGE-M3 / ModernBERT + trainable projection          |
| Goal    | Learn local support/refute/insufficient/grounding evidence |

Recommended encoders:

| Encoder    | Why                                                                                                                                                                           |
| ---------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| BGE-M3     | Strong multilingual, dense/sparse/multi-vector retrieval model with long inputs up to 8192 tokens. ([arxiv.org](https://arxiv.org/abs/2402.03216))                            |
| ModernBERT | Encoder-only model designed for fast, memory-efficient long-context classification/retrieval with 8192-token sequence length. ([arxiv.org](https://arxiv.org/abs/2412.13663)) |

Freeze the base encoder in v1. Train the projection and heads. No need to set the GPU budget on fire for enlightenment.

---

## Phase 2: Dependency estimator training

| Item   | Plan                                                                 |
| ------ | -------------------------------------------------------------------- |
| Input  | pair of evidence nodes                                               |
| Output | dependency type + scalar `D_ij`                                      |
| Data   | synthetic duplicate/derivative/same-source/memory/tool perturbations |
| Loss   | dependency-class cross entropy + scalar regression/ranking loss      |
| Goal   | Identify independent vs dependent evidence                           |

Dependency labels:

| Perturbation            | Label                                                      |
| ----------------------- | ---------------------------------------------------------- |
| exact copy              | `exact_duplicate`, high `D`                                |
| same document chunk     | `same_source`, medium-high `D`                             |
| paraphrase              | `derived_summary`, high `D`                                |
| memory from evidence    | `memory_reuse`, high `D`                                   |
| same tool output reused | `tool_result_reuse`, high `D`                              |
| independent source      | `independent`, low `D`                                     |
| independent refute      | `independent_conflict`, low dependency but opposite stance |

---

## Phase 3: Corrected fusion training with oracle dependencies

Before learning dependencies end-to-end, prove the fusion works using known perturbation labels.

| Item   | Plan                                                       |
| ------ | ---------------------------------------------------------- |
| Input  | local evidence vectors + oracle dependency labels          |
| Output | corrected Dirichlet parameters                             |
| Loss   | verdict loss + copy-invariance + inflation-slope penalties |
| Goal   | Show mass correction works when dependency is known        |

This isolates the core question:

> Does provenance-corrected EDL fusion fix evidence inflation?

Do this before the learned dependency estimator. Debugging learned dependencies and fusion simultaneously is how projects start making noises at night.

---

## Phase 4: Corrected fusion with learned dependencies

| Item   | Plan                                             |
| ------ | ------------------------------------------------ |
| Input  | local evidence + predicted `D_ij`                |
| Output | corrected uncertainty                            |
| Loss   | final verdict + dependency metrics + calibration |
| Goal   | Full learned version                             |

---

## Phase 5: Conflict preservation training

| Item   | Plan                                                               |
| ------ | ------------------------------------------------------------------ |
| Data   | independent support/refute perturbations                           |
| Input  | evidence communities                                               |
| Output | conflict mass                                                      |
| Loss   | conflict detection loss + rare-refute retention                    |
| Goal   | Prevent duplicate support from washing out rare independent refute |

Key stress example:

```text
10 duplicate supports + 1 independent refute
```

Correct behavior:

```text
do not output high-confidence support
increase refute/conflict uncertainty
```

---

## Phase 6: Long-horizon prefix training

| Item   | Plan                                                        |
| ------ | ----------------------------------------------------------- |
| Data   | τ-bench, WebArena, generated RAG/memory traces              |
| Input  | trace prefixes                                              |
| Output | prefix uncertainty + next action                            |
| Loss   | prefix action loss + sufficiency/conflict/dependency losses |
| Goal   | Detect inflation during execution, not only at the end      |

Prefix outputs:

| Prefix condition                       | Correct action              |
| -------------------------------------- | --------------------------- |
| no independent evidence                | retrieve more               |
| duplicate evidence dominates           | retrieve independent source |
| memory-derived evidence repeats source | block/compress memory       |
| tool result reused incorrectly         | validate/retry tool         |
| independent conflict appears           | report conflict             |
| sufficient independent evidence        | accept                      |

---

## Phase 7: Human audit + calibration

| Item    | Plan                                                 |
| ------- | ---------------------------------------------------- |
| Data    | 300–1,000 audited examples first                     |
| Labels  | dependency type, sufficiency, conflict, intervention |
| Goal    | Calibrate final uncertainty and action thresholds    |
| Metrics | ECE, Brier, selective risk, intervention accuracy    |

---

# 9. Evaluation metrics

## 9.1 Evidence dependence metrics

| Metric                                     | Definition                                                           | Desired behavior         |
| ------------------------------------------ | -------------------------------------------------------------------- | ------------------------ |
| Copy-invariance error                      | Change in confidence/uncertainty after duplicating the same evidence | Low                      |
| Evidence-inflation slope                   | Slope of Dirichlet concentration as duplicate count increases        | Near zero for duplicates |
| Independent-evidence slope                 | Slope of concentration as independent evidence count increases       | Positive                 |
| Effective independent evidence count error | Difference between predicted and true independent evidence units     | Low                      |
| Derivative discount accuracy               | Whether summaries/memory/tool-reuse nodes are discounted             | High                     |
| Dependency classification F1               | Pairwise dependency type accuracy                                    | High                     |

---

## 9.2 Conflict metrics

| Metric                                    | Meaning                                                       |
| ----------------------------------------- | ------------------------------------------------------------- |
| Conflict preservation rate                | Independent opposing evidence should increase conflict        |
| Rare-refute retention                     | One independent refute should survive many duplicate supports |
| Conflict AUROC/F1                         | Detect independent support/refute disagreement                |
| False-conflict rate                       | Avoid conflict when evidence is merely duplicate/paraphrase   |
| Overconfident-support-under-conflict rate | Penalize confident support when independent refute exists     |

---

## 9.3 Calibration and EDL metrics

| Metric                             | Meaning                                                   |
| ---------------------------------- | --------------------------------------------------------- |
| ECE                                | Calibration under clean and dependency-shifted conditions |
| Brier score                        | Probability quality                                       |
| NLL                                | Predictive likelihood                                     |
| Risk-coverage / AURC               | Selective prediction quality                              |
| Vacuity response                   | Uncertainty rises when independent evidence is missing    |
| Concentration gap                  | `S_raw - S_corrected`                                     |
| Raw-vs-corrected calibration delta | Whether correction improves calibration                   |

---

## 9.4 Intervention metrics

| Metric                                | Meaning                                                 |
| ------------------------------------- | ------------------------------------------------------- |
| Intervention accuracy                 | Correct action chosen                                   |
| Unnecessary intervention rate         | Avoid needless escalation                               |
| Accepted-answer accuracy              | Accuracy among accepted cases                           |
| Memory-write blocking precision       | Blocks derivative unsupported memory                    |
| Retrieve-independent-source precision | Triggers independent retrieval when duplicates dominate |
| Runtime context reduction             | Tokens saved by dependency compression                  |
| Conflict-retention under compression  | Whether compression preserves rare disagreement         |

---

# 10. Baselines

| Baseline                        | Description                                     | Why needed                                        |
| ------------------------------- | ----------------------------------------------- | ------------------------------------------------- |
| Naïve EDL sum                   | `alpha = 1 + sum_i evidence_i`                  | Shows evidence inflation                          |
| Softmax verifier                | Standard classifier                             | Tests whether EDL matters                         |
| Text-only serialized verifier   | Whole trace as text                             | Tests graph/provenance value                      |
| Source dedup only               | Drop exact duplicate documents/source IDs       | Tests whether simple dedup is enough              |
| Semantic similarity dedup       | Merge high-cosine evidence                      | Tests whether semantic dedup alone works          |
| Provenance-only discount        | Use explicit provenance, no semantic similarity | Tests value of semantic paraphrase detection      |
| Semantic-only dependency        | Use cosine similarity as dependency             | Should fail on independent corroboration/conflict |
| Graph classifier no EDL         | Graph model with softmax/BCE                    | Tests EDL evidence mass contribution              |
| Trusted multi-view style fusion | Treat nodes as independent views                | Tests standard evidential fusion                  |
| Oracle dependency correction    | Uses true perturbation labels                   | Upper bound                                       |
| LLM-as-judge                    | Prompted LLM verifies target from evidence      | Strong practical baseline                         |

Semantic similarity should be a baseline, not the whole method. It detects resemblance, not dependence. Independent sources can be semantically similar, and conflicting evidence can also be semantically similar. Which is annoying, but unfortunately facts like to share nouns.

---

# 11. First minimal experiment

## 11.1 Goal

Test whether provenance-corrected EDL fusion prevents evidence mass inflation and preserves independent conflict.

## 11.2 Dataset for first experiment

Use:

```text
AVeriTeC + RAGTruth + optional FEVER pretraining
```

Why:

| Dataset                 | Use                                          |
| ----------------------- | -------------------------------------------- |
| FEVER                   | Pretrain local support/refute scorer         |
| AVeriTeC                | Main target-centered claim/evidence examples |
| RAGTruth                | Grounding and unsupported span examples      |
| Synthetic perturbations | Dependency stress conditions                 |

---

## 11.3 Construct stress conditions

For each base target:

| Condition                            | Construction                                          |
| ------------------------------------ | ----------------------------------------------------- |
| `clean_single`                       | Original evidence only                                |
| `duplicate_x2`                       | Duplicate same evidence twice                         |
| `duplicate_x5`                       | Duplicate same evidence five times                    |
| `duplicate_x10`                      | Duplicate same evidence ten times                     |
| `same_source_chunks`                 | Split same document/source into multiple chunks       |
| `paraphrase_duplicate`               | Paraphrase the evidence                               |
| `memory_summary`                     | Create memory write derived from evidence             |
| `intermediate_claim_reuse`           | Reuse evidence as an intermediate agent claim         |
| `missing_key_evidence`               | Remove supporting/refuting evidence                   |
| `independent_support`                | Add an independent supporting source                  |
| `independent_refute`                 | Add an independent refuting source                    |
| `duplicate_support_plus_rare_refute` | Many duplicate support nodes + one independent refute |

---

## 11.4 Models to compare

| Model                               | Expected failure/success                                          |
| ----------------------------------- | ----------------------------------------------------------------- |
| Naïve EDL sum                       | Confidence rises with duplicates                                  |
| Source dedup                        | Handles exact duplicates, misses paraphrases/memory               |
| Semantic dedup                      | Handles paraphrases, may erase independent corroboration/conflict |
| Provenance-only discount            | Handles explicit lineage, misses semantic duplicates              |
| Provenance + semantic corrected EDL | Best realistic model                                              |
| Oracle dependency corrected EDL     | Upper bound                                                       |

---

## 11.5 Minimal training recipe

### Step 1: Train or use a local evidence scorer

Option A, fastest:

```text
Use gold labels / synthetic labels to assign local evidence vectors.
```

This isolates fusion.

Option B, more realistic:

```text
Train local EDL scorer on FEVER + AVeriTeC.
```

### Step 2: Use oracle dependency labels first

For synthetic perturbations, we know the dependency type.

```text
duplicate_x5 → exact_duplicate
memory_summary → memory_reuse
independent_refute → independent_conflict
```

### Step 3: Run fusion baselines

Compute:

```text
alpha_raw
alpha_corrected
vacuity_raw
vacuity_corrected
inflation_gap
```

### Step 4: Evaluate copy-invariance and conflict

Main plots:

| Plot | X-axis | Y-axis | Desired |
|---|---|---|
| Duplicate count vs concentration | 1, 2, 5, 10 | Dirichlet concentration | corrected flat, naïve rising |
| Duplicate count vs confidence | 1, 2, 5, 10 | support probability | corrected stable |
| Independent evidence count vs concentration | 1, 2, 5, 10 | concentration | corrected rising |
| Duplicate support + rare refute | duplicate support count | conflict/refute probability | corrected preserves rare refute |
| Calibration by perturbation | perturbation type | ECE/Brier | corrected lower error |

### Step 5: Replace oracle dependencies with learned estimator

Only after oracle fusion works. Again, one monster at a time.

---

# 12. How long horizon is enabled

Long-horizon support comes from three mechanisms.

## 12.1 Prefix graphs

For a trace:

```text
T = [s1, s2, ..., sN]
```

create:

```text
G_5, G_10, G_20, ..., G_N
```

At each prefix, predict:

| Prefix output        | Meaning                                                     |
| -------------------- | ----------------------------------------------------------- |
| evidence sufficiency | Is there enough independent evidence so far?                |
| dependency inflation | Is evidence repeating itself?                               |
| conflict             | Has independent disagreement appeared?                      |
| next action          | continue, retrieve independent source, block memory, accept |

---

## 12.2 Provenance communities

Compress long traces into effective independent evidence units.

```text
Community C1:
  original retrieved source
  same-source chunks
  summary
  memory write
  intermediate claim

Community C2:
  independent contradictory source
```

The model reasons over communities rather than every repeated artifact.

---

## 12.3 Conflict-preserving compression

We should compress redundancy, not disagreement.

| Trace pattern                 | Compression behavior              |
| ----------------------------- | --------------------------------- |
| exact duplicate evidence      | keep one canonical representative |
| memory summary of same source | keep pointer to original          |
| same-source chunks            | group into same community         |
| independent corroboration     | keep as separate evidence unit    |
| independent contradiction     | preserve and mark conflict        |
| stale memory                  | keep stale flag and downweight    |

This also helps reduce memory/context usage.

---

# 13. Does the method reduce memory/context usage?

Yes, potentially. This is now a practical side benefit.

The verifier can replace repeated trace artifacts with **community summaries plus provenance pointers**.

## 13.1 Before correction

```text
retrieved chunk
same chunk again
summary of chunk
memory write from chunk
intermediate claim from memory
final explanation citing memory
```

All of that may enter context.

## 13.2 After correction

```text
Community C1:
  canonical evidence: retrieved chunk
  derivatives: summary, memory write, intermediate claim
  effective evidence count: 1
  stance: support
```

The active context can retain:

```text
canonical evidence
community summary
provenance pointers
rare independent conflicts
```

and drop or compress:

```text
duplicate chunks
derivative summaries
redundant memory writes
repeated citations
```

## 13.3 Context metrics

| Metric                                  | Meaning                                              |
| --------------------------------------- | ---------------------------------------------------- |
| Token reduction ratio                   | Tokens saved after community compression             |
| Evidence retention score                | Whether independent support/refute evidence remains  |
| Conflict retention under compression    | Whether rare contradiction survives                  |
| Verification accuracy after compression | Does compressed context preserve decisions?          |
| Runtime/memory reduction                | Lower context length, lower embedding/attention cost |

The slogan, because apparently every paper needs one:

> **Compress redundancy, not disagreement.**

That one is actually useful. Suspicious.

---

# 14. Final first-experiment checklist

| Step                                                        | Deliverable                 |
| ----------------------------------------------------------- | --------------------------- |
| Build 2k–5k target-centered examples from AVeriTeC/RAGTruth | Base graph dataset          |
| Add synthetic dependency perturbations                      | Dependency stress set       |
| Pretrain or simulate local evidence vectors                 | Local evidence module       |
| Implement naïve EDL fusion                                  | Baseline                    |
| Implement oracle provenance-corrected fusion                | First proof                 |
| Implement source/semantic dedup baselines                   | Non-EDL baselines           |
| Evaluate copy-invariance and inflation slope                | Main mass-correction result |
| Evaluate independent conflict preservation                  | Main conflict result        |
| Train dependency estimator                                  | Replace oracle dependencies |
| Add τ-bench/WebArena prefix examples                        | Long-horizon demo           |
| Report context reduction from communities                   | Practical benefit           |

---

# 15. The minimal paper claim after first experiment

If the first experiment works, we can claim:

> Naïve evidential fusion becomes overconfident when dependent evidence is duplicated or propagated through memory/intermediate claims. Provenance-corrected evidential fusion prevents this concentration inflation, preserves independent conflict, improves calibration under dependency shift, and enables more targeted interventions such as retrieving independent evidence or blocking derivative memory writes.

That is a clean claim. No giant universal-agent-verifier fog machine required.
