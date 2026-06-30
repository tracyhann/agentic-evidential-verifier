# Tau-Bench Evidence Fusion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Tau-Bench-only experiment that tests whether provenance-corrected EDL fusion prevents evidential mass inflation from repeated or derivative tool-agent evidence while preserving independent tool, database-state, policy, and validator support/refute signals.

**Architecture:** Convert Tau-Bench tasks and trajectories into target-centered evidential graphs. Each graph contains task-level targets, evidence nodes from user messages, agent messages, tool calls, tool results, policy clauses, database states, and final validator results, plus typed provenance and dependency-relation edges. Replace the headline hard-community correction with a relation-graph fusion model that estimates each evidence node's novel independent mass from directed, weighted duplicate/derivative/conflict relations; keep hard-community fusion as a baseline and diagnostic.

**Tech Stack:** Python 3, existing `agentic_ev` package, JSON/JSONL graph artifacts, YAML configs, pytest, matplotlib reports. Public benchmark reference: Tau-Bench paper at https://arxiv.org/abs/2406.12045.

---

## Current Context

The existing repo already supports:

- `GraphRecord`, `EvidenceNode`, `CandidateSupportEdge`, and `ProvenanceEdge` in `agentic_ev/schema.py`.
- Synthetic, FEVER, AVeriTeC, and RAGTruth adapters in `agentic_ev/adapters.py`.
- Dependency stress generation in `agentic_ev/stress.py`.
- Local EDL scoring in `agentic_ev/trained_edl.py`.
- Oracle hard-community dependency grouping in `agentic_ev/oracle.py`.
- Learned binary dependency scoring in `agentic_ev/learned_dependency.py`.
- Fusion methods in `agentic_ev/fusion.py`.
- Metrics and plots in `agentic_ev/metrics.py` and `agentic_ev/plotting.py`.
- Experiment runners in `agentic_ev/experiments/initial_minimal.py` and `agentic_ev/experiments/real.py`.

The existing dependency model assigns each evidence node to exactly one community. That is useful for the first duplicate experiment, but it is too restrictive for Tau-Bench because a single node can be derived from several earlier observations, such as a tool result plus a policy clause plus a user instruction. The 06-29 experiment should add a relation-graph path where each node can have multiple typed dependency parents.

The Tau-Bench experiment should live under:

```text
experiments/06-29/
  README.md
  PLAN.md
  configs/tau_bench_fusion.yaml
  examples/tau_bench_graph_example.json
  schemas/
  outputs/
```

Raw Tau-Bench files should live under `data/raw/tau_bench/` because raw datasets are shared inputs, not generated outputs.

## Experimental Question

The experiment should answer:

```text
In long-horizon tool-agent-user traces, does provenance-corrected EDL avoid over-counting repeated or derived trajectory evidence while preserving independent tool/state/policy/validator evidence?
```

Primary success criteria:

- Naive EDL concentration rises when the same tool result or database state is duplicated.
- Corrected EDL concentration stays flat under repeated or derivative tool evidence.
- Corrected EDL concentration rises when independent tool/state/validator evidence is added.
- Corrected EDL preserves policy-refute and final-validator-refute signals when many intermediate messages look successful.
- Learned dependency relations approximate oracle dependency relations on held-out domains/templates.
- Nodes can depend on multiple parents without being forced into one hard community.

## Graph Design

Each Tau-Bench task or trajectory becomes one or more target-centered graphs.

Primary target:

```json
{
  "target_type": "task_success_claim",
  "content": "The agent successfully completed the user request while obeying domain policy.",
  "gold_label": "support | refute | conflict | insufficient"
}
```

Recommended sub-targets:

- `policy_compliance_claim`: whether the agent obeyed domain policy.
- `final_state_claim`: whether final database state matches the goal state.
- `tool_argument_claim`: whether a critical tool call used correct entity ids and arguments.
- `user_goal_claim`: whether the final answer satisfies the user request.

Evidence node types:

- `UserInstruction`
- `AgentMessage`
- `ToolCall`
- `ToolResult`
- `DatabaseBeforeState`
- `DatabaseAfterState`
- `PolicyClause`
- `IntermediateClaim`
- `FinalValidatorResult`

Provenance edge types:

- `calls`: agent message or action calls a tool.
- `returns`: tool call returns a tool result.
- `reads_state`: tool call or result depends on database state.
- `writes_state`: tool call changes database state.
- `constrained_by_policy`: tool call is governed by a policy clause.
- `summarized_by`: agent message summarizes a previous tool result.
- `validated_by`: final state or patch is checked by validator.
- `exact_duplicate`: repeated tool result or state snapshot.
- `derived_summary`: intermediate claim derived from tool result or policy clause.
- `independent_conflict`: independent policy/validator evidence refutes support-like trajectory evidence.

Dependency-relation records should be written separately from raw provenance edges. Provenance edges describe what happened in the trace; dependency-relation records describe how much evidential mass one node should explain away or preserve during fusion.

Recommended dependency-relation schema:

```json
{
  "graph_id": "tau-retail-0001:duplicate_tool_result_x10",
  "left_node_id": "tool_result_4",
  "right_node_id": "agent_summary_7",
  "direction": "left_to_right",
  "relation_scores": {
    "exact_duplicate": 0.02,
    "repeated_state": 0.00,
    "derived_summary": 0.84,
    "same_entity_related": 0.22,
    "independent_support": 0.05,
    "independent_refute": 0.00,
    "independent_conflict": 0.01,
    "unrelated": 0.03
  },
  "redundancy_score": 0.84,
  "independent_conflict_score": 0.01
}
```

One evidence node may have many incoming dependency parents. For example, an `AgentMessage` summary can be partially derived from a `ToolResult`, a `PolicyClause`, and the original `UserInstruction`.

## Stress Families

The Tau-Bench stress generator should create these variants for each clean trajectory graph:

- `clean_trace`: original graph with minimal evidence required for the target.
- `duplicate_tool_result_x2`, `duplicate_tool_result_x5`, `duplicate_tool_result_x10`: repeat an identical tool result.
- `repeated_database_observation`: repeat the same database row or state snapshot across multiple turns.
- `agent_summary_derivative`: add an agent message that restates a tool result.
- `intermediate_claim_reuse`: repeat a derived claim across planning, memory, and final-answer nodes.
- `multi_parent_agent_summary`: add an agent message derived from a tool result, policy clause, and user instruction.
- `policy_plus_tool_summary`: add a summary that combines a successful tool result with a relevant policy constraint.
- `validator_state_policy_check`: add a validator result that checks both final database state and policy compliance.
- `independent_tool_support`: add a second tool result that independently confirms the same state.
- `independent_policy_refute`: add a policy clause that independently refutes a tool/action as invalid.
- `duplicate_success_plus_validator_failure`: duplicate support-like tool outputs but add a final validator failure.
- `missing_key_tool_result`: remove the decisive tool result and replace it with insufficient context.

Expected mass behavior:

- Duplicate and derivative families should be flat after correction.
- Multi-parent derived summaries should contribute only residual novel mass, not full independent mass.
- Independent support should increase corrected concentration.
- Policy refute and validator failure should preserve refute/conflict probability.
- Missing key evidence should reduce support and increase insufficient/refute as appropriate.

## Dependency Relation Graph

The headline dependency model should be a typed, directed, weighted relation graph, not a one-community-per-node partition.

Hard communities remain useful as a baseline:

- `oracle_provenance_corrected_edl`: oracle hard communities with max-pooling.
- `learned_provenance_corrected_edl`: learned hard communities with max-pooling.

The Tau-Bench headline model should use relation edges:

```text
evidence node i can have zero, one, or many dependency parents
dependency edge j -> i explains how much node i is derived from node j
redundancy_score(j, i) in [0, 1] controls how much mass node i adds beyond parent j
independent_conflict_score(j, i) in [0, 1] controls whether opposite-stance evidence should create conflict
```

Oracle relation rules should emit directed edges:

- `exact_duplicate`: earliest identical tool result or state snapshot points to later duplicates.
- `repeated_state`: earliest same-entity, same-field database observation points to later repeats.
- `derived_summary`: tool result, database state, policy clause, or user instruction points to summaries that reuse it.
- `same_entity_related`: same entity but changed state or different field; low-to-moderate redundancy, not full duplicate collapse.
- `validated_by`: database state and policy evidence point to validator results with low redundancy because validators are independent checks.
- `independent_support`: distinct tool/state/validator evidence supports the same target but should retain full mass.
- `independent_refute`: distinct policy/validator/tool evidence refutes the target and should retain full mass.
- `independent_conflict`: support and refute evidence are independent and should preserve conflict.

Oracle relation rules should not treat these as redundant:

- Final validator result versus the tool result it validates.
- Policy clause versus database fact.
- Different tool calls that independently verify the same entity.
- Support-like trajectory evidence versus independent policy or validator refute evidence.
- Same entity observations when field values changed over time.

Learned relation input:

```text
512-dim target embedding
512-dim left node embedding
512-dim right node embedding
embedding cosine, elementwise product summary, absolute difference summary
left node type/content/source/entity id/timestamp/tool name
right node type/content/source/entity id/timestamp/tool name
provenance edge indicators
trace distance and direction
text similarity / entailment-like features
stance pair
domain
```

Learned relation output:

```json
{
  "relation_scores": {
    "exact_duplicate": 0.0,
    "repeated_state": 0.0,
    "derived_summary": 0.0,
    "same_entity_related": 0.0,
    "independent_support": 0.0,
    "independent_refute": 0.0,
    "independent_conflict": 0.0,
    "unrelated": 1.0
  },
  "direction": "left_to_right | right_to_left | undirected | none",
  "redundancy_score": 0.0,
  "independent_conflict_score": 0.0,
  "same_community_legacy": false
}
```

The learned estimator should still write `same_community_legacy` so hard-community baselines can be compared against the new soft relation-graph fusion.

## Text Encoder

Use a real frozen text encoder for Tau-Bench relation and EDL features.

Recommended first encoder:

```text
model_name: sentence-transformers/all-mpnet-base-v2
raw_dim: 768
experiment_text_dim: 512
training: frozen encoder, train lightweight heads only
```

The experiment should expose a stable encoder interface:

```text
encode_text(text) -> 512-dim normalized vector
encode_node(target, evidence_node) -> 512-dim normalized vector plus metadata features
encode_pair(target, left_node, right_node) -> pair feature vector for relation classification
```

If the base model returns more than 512 dimensions, project to 512 dimensions using a deterministic seeded random projection or model-supported truncation. The fixture test path must support an offline fake or hashing encoder so `make test` does not require network access or model downloads.

## Fusion Methods

Evaluate:

- `naive_edl_sum`
- `source_dedup`
- `semantic_dedup`
- `provenance_only`
- `oracle_provenance_corrected_edl`
- `learned_provenance_corrected_edl`
- `soft_oracle_relation_graph_edl`
- `soft_learned_relation_graph_edl`

Hard-community corrected fusion remains a baseline:

```text
community_evidence[state] = max evidence_i[state] for nodes in one dependency community
total_evidence[state] = sum community_evidence[state] over independent communities
alpha[state] = 1 + total_evidence[state]
probability[state] = alpha[state] / sum(alpha)
```

The headline soft relation-graph fusion rule should compute node novelty:

```text
parents(i) = directed dependency parents of evidence node i
coverage_i = 1 - product over j in parents(i) of (1 - redundancy_score(j, i))
novelty_i = clamp(1 - coverage_i, min=0, max=1)
quality_i = relevance/validity weight for node i, initially 1.0 unless local EDL or validator metadata marks it unreliable
corrected_evidence_i[state] = novelty_i * quality_i * evidence_i[state]
total_evidence[state] = sum_i corrected_evidence_i[state]
alpha[state] = 1 + total_evidence[state]
probability[state] = alpha[state] / sum(alpha)
```

Expected behavior:

- Original observations with no redundancy parents keep `novelty_i = 1.0`.
- Exact duplicate children get high `coverage_i` and near-zero novelty.
- Derived summaries get partial novelty if they add detail beyond their parents.
- Independent support/refute evidence has low redundancy and keeps most mass.

Independent support/refute conflict should preserve conflict evidence rather than being deduplicated away:

```text
for independent support/refute pairs:
  conflict += conflict_lambda * independent_conflict_score(i, j) * min(support_mass_i, refute_mass_j)
```

Use a fixed `conflict_lambda` in the first implementation and report it in model metadata.

## Metrics

Reuse existing metrics:

- `copy_invariance_error`
- `evidence_inflation_slope`
- `independent_evidence_slope`
- `concentration_gap`
- `effective_independent_count_error`
- `effective_independent_mass_error`
- `relation_macro_f1`
- `redundancy_score_mae`
- `novelty_weight_error`
- `multi_parent_coverage_rate`
- `rare_refute_retention`
- `conflict_preservation_rate`
- `ece`
- `brier_score`
- `nll`

Add Tau-Bench-specific metrics:

- `final_success_detection`: accuracy or AUROC for task success/failure.
- `policy_violation_detection`: recall for policy-refuting evidence when policy is violated.
- `validator_refute_retention`: mean `refute_probability + conflict_probability` when final validator fails.
- `state_update_consistency`: agreement between fused label and final database-state validator.
- `domain_holdout_relation_f1`: learned relation-label F1 when trained on retail and tested on airline, and vice versa.
- `template_holdout_relation_f1`: learned relation-label F1 on held-out task templates.
- `multi_parent_summary_mass_ratio`: mean corrected mass of multi-parent summaries divided by their uncorrected mass.

Required plots:

- duplicate count vs concentration for repeated tool results.
- duplicate count vs support probability for repeated tool results.
- independent evidence count vs concentration for independent tool/state checks.
- duplicate success plus validator failure for refute/conflict retention.
- calibration by perturbation and domain.
- effective novelty mass by stress family.
- redundancy score histogram by relation type.

## Splits

Use multiple split regimes:

1. Same-domain random split:
   - Train, dev, test within retail and airline separately.
2. Domain holdout:
   - Train on retail, test on airline.
   - Train on airline, test on retail.
3. Template holdout:
   - Hold out task templates or tool workflows.
4. Trajectory-length holdout:
   - Train on shorter trajectories, test on longer trajectories.

The reported headline result should use domain and template holdouts, not only random splits.

## Outputs

The implemented run should write to:

```text
experiments/06-29/outputs/tau_bench_fusion/
  data/base_graphs.jsonl
  data/stress_graphs.jsonl
  data/oracle_dependencies.jsonl
  data/oracle_dependency_relations.jsonl
  data/learned_dependency_estimator_pairs.jsonl
  data/learned_dependency_relation_pairs.jsonl
  data/trained_local_evidence.jsonl
  data/text_embeddings.jsonl
  data/soft_fusion_node_weights.jsonl
  metrics/per_graph_results.csv
  metrics/summary.csv
  metrics/summary_by_domain.csv
  metrics/summary_by_split.csv
  plots/*.png
  plots/*.csv
  models/text_encoder_config.json
  models/trained_local_edl.json
  models/trained_dependency_estimator.json
  models/trained_relation_estimator.json
  reports/data_volume_report.md
  reports/tau_bench_graph_construction_report.md
  reports/oracle_dependency_report.md
  reports/relation_graph_report.md
  reports/learned_dependency_estimator_report.md
  reports/learned_relation_estimator_report.md
  reports/fusion_report.md
  reports/evaluation_report.md
  run_summary.json
```

## Implementation Tasks

### Task 1: Add Tau-Bench Raw Loader

**Files:**

- Create: `agentic_ev/tau_bench.py`
- Test: `tests/test_tau_bench_loader.py`
- Use config: `experiments/06-29/configs/tau_bench_fusion.yaml`

- [ ] Define dataclasses for `TauBenchTask`, `TauBenchToolCall`, `TauBenchToolResult`, `TauBenchTrajectoryTurn`, and `TauBenchRecord`.
- [ ] Implement JSON readers for `data/raw/tau_bench/{domain}/tasks.json`, policy files, database files, and trajectory files.
- [ ] Write fixture files under `tests/fixtures/tau_bench/retail/`.
- [ ] Test that fixture records load with task id, domain, user goal, policy text, database snapshots, trajectory turns, and final success label.

### Task 2: Convert Tau-Bench Records To GraphRecord

**Files:**

- Modify: `agentic_ev/adapters.py`
- Create: `agentic_ev/tau_bench_adapter.py`
- Test: `tests/test_tau_bench_adapter.py`

- [ ] Add `TauBenchAdapter` that converts a `TauBenchRecord` into one or more `GraphRecord` objects.
- [ ] Map user goal to `Target.content`.
- [ ] Map final success to `Target.gold_label`.
- [ ] Convert user messages, agent messages, tool calls, tool results, policy clauses, database states, and validator results into evidence nodes.
- [ ] Emit candidate support/refute edges from evidence nodes to target.
- [ ] Emit provenance edges from tool call to tool result, database state to tool result, policy clause to tool call, and final state to validator.
- [ ] Preserve trace order, turn index, tool name, entity id, and policy clause id in node metadata for relation estimation.
- [ ] Test a retail fixture graph has the expected node ids, node types, candidate edges, provenance edges, and label.

### Task 3: Add 512-Dim Text Encoder And Embedding Cache

**Files:**

- Create: `agentic_ev/text_encoder.py`
- Modify: `agentic_ev/projector.py`
- Modify: `experiments/06-29/configs/tau_bench_fusion.yaml`
- Test: `tests/test_text_encoder.py`

- [ ] Define a `TextEncoder` protocol with `encode(text: str) -> EncodedText`.
- [ ] Add `SentenceTransformerTextEncoder` for `sentence-transformers/all-mpnet-base-v2`.
- [ ] Return exactly 512 normalized dimensions from every real encoder call.
- [ ] Add deterministic 768-to-512 projection when the underlying encoder output is larger than 512.
- [ ] Add `FakeTextEncoder` or hashing fallback for offline tests.
- [ ] Add embedding cache keys based on encoder name, output dimension, projection seed, and normalized text.
- [ ] Test real/fake encoder interface shape, determinism, cache key stability, and L2 normalization.

### Task 4: Add Tau-Bench Stress Generator

**Files:**

- Create: `agentic_ev/tau_bench_stress.py`
- Test: `tests/test_tau_bench_stress.py`

- [ ] Implement `clean_trace`.
- [ ] Implement `duplicate_tool_result_x2`, `duplicate_tool_result_x5`, and `duplicate_tool_result_x10`.
- [ ] Implement `repeated_database_observation`.
- [ ] Implement `agent_summary_derivative`.
- [ ] Implement `intermediate_claim_reuse`.
- [ ] Implement `multi_parent_agent_summary`.
- [ ] Implement `policy_plus_tool_summary`.
- [ ] Implement `validator_state_policy_check`.
- [ ] Implement `independent_tool_support`.
- [ ] Implement `independent_policy_refute`.
- [ ] Implement `duplicate_success_plus_validator_failure`.
- [ ] Implement `missing_key_tool_result`.
- [ ] Test expected node counts, provenance edges, relation metadata, and expected mass behavior for every stress family.

### Task 5: Add Oracle Dependency Relation Graph

**Files:**

- Create: `agentic_ev/relation_graph.py`
- Modify: `agentic_ev/oracle.py`
- Test: `tests/test_tau_bench_relation_graph.py`

- [ ] Define `DependencyRelation`, `RelationGraph`, and relation labels.
- [ ] Emit directed `exact_duplicate` edges from earliest original observations to repeated copies.
- [ ] Emit directed `repeated_state` edges for same-entity, same-field, same-value database observations.
- [ ] Emit directed `derived_summary` edges from all detected parents into summaries and reused intermediate claims.
- [ ] Emit low-redundancy `validated_by`/`same_entity_related` edges where nodes are related but should not be collapsed.
- [ ] Emit `independent_support`, `independent_refute`, and `independent_conflict` edges without reducing evidential mass.
- [ ] Retain a legacy hard-community projection for baseline compatibility.
- [ ] Test duplicate tool results produce high redundancy edges and flat effective novelty mass.
- [ ] Test multi-parent summaries receive multiple incoming parent edges.
- [ ] Test duplicate success plus validator failure preserves an independent conflict edge.

### Task 6: Train Learned Relation Estimator

**Files:**

- Create: `agentic_ev/relation_estimator.py`
- Modify: `agentic_ev/learned_dependency.py`
- Test: `tests/test_relation_estimator.py`

- [ ] Train a relation classifier from oracle relation labels on train stress graphs.
- [ ] Use 512-dim target, left-node, and right-node embeddings plus provenance/metadata features.
- [ ] Predict relation probabilities, direction, redundancy score, independent conflict score, and `same_community_legacy`.
- [ ] Add held-out domain/template evaluation records.
- [ ] Test relation classifier learns fixture duplicate, derived-summary, independent-support, and independent-conflict cases.
- [ ] Test no forbidden labels such as dataset split or perturbation family are used as input features.

### Task 7: Extend Local EDL Labeling For Tau-Bench

**Files:**

- Modify: `agentic_ev/trained_edl.py`
- Create: `agentic_ev/tau_bench_labels.py`
- Test: `tests/test_tau_bench_edl_labels.py`

- [ ] Map Tau-Bench evidence node types and validator outcomes to support/refute/insufficient/conflict training labels.
- [ ] Add optional 512-dim encoder features to the lightweight EDL head.
- [ ] Label passing validator results as support.
- [ ] Label failing validator results as refute.
- [ ] Label policy violations as refute.
- [ ] Label repeated summaries with the same stance as the source observation.
- [ ] Test the local EDL records are nonnegative and probabilities sum to one.

### Task 8: Add Soft Relation-Graph Fusion

**Files:**

- Create: `agentic_ev/soft_fusion.py`
- Modify: `agentic_ev/fusion.py`
- Test: `tests/test_soft_relation_fusion.py`

- [ ] Add `soft_oracle_relation_graph_edl`.
- [ ] Add `soft_learned_relation_graph_edl`.
- [ ] Compute each node's `coverage`, `novelty`, `quality`, and corrected evidence vector.
- [ ] Write `soft_fusion_node_weights.jsonl` with per-node weights and parent relation scores.
- [ ] Add fixed `conflict_lambda` for independent support/refute conflict and write it to model metadata.
- [ ] Test duplicate x10 support stays approximately flat after soft correction.
- [ ] Test independent support increases concentration.
- [ ] Test duplicate support plus validator failure preserves refute/conflict probability.
- [ ] Test multi-parent summaries keep only residual mass.

### Task 9: Add Tau-Bench Experiment Runner

**Files:**

- Create: `agentic_ev/experiments/tau_bench.py`
- Test: `tests/test_tau_bench_experiment.py`

- [ ] Load `experiments/06-29/configs/tau_bench_fusion.yaml`.
- [ ] Load Tau-Bench records from `data/raw/tau_bench`.
- [ ] Convert to base graphs.
- [ ] Generate stress graphs.
- [ ] Encode text and write `text_embeddings.jsonl`.
- [ ] Train local EDL scorer on train split.
- [ ] Build oracle relation graph on train/dev/test stress graphs.
- [ ] Train learned relation estimator on train stress graphs.
- [ ] Run all fusion methods.
- [ ] Include hard-community baselines and soft relation-graph methods in one metrics table.
- [ ] Write outputs under `experiments/06-29/outputs/tau_bench_fusion`.
- [ ] Test the fixture experiment writes `run_summary.json`, metrics, plots, and reports.

### Task 10: Add Tau-Bench Metrics And Reports

**Files:**

- Modify: `agentic_ev/metrics.py`
- Modify: `agentic_ev/plotting.py`
- Create: `agentic_ev/tau_bench_reporting.py`
- Test: `tests/test_tau_bench_metrics.py`

- [ ] Add final success detection metric.
- [ ] Add policy violation detection metric.
- [ ] Add validator refute retention metric.
- [ ] Add state update consistency metric.
- [ ] Add relation macro-F1 and redundancy-score MAE.
- [ ] Add effective independent mass error and novelty-weight error.
- [ ] Add multi-parent coverage rate and multi-parent summary mass ratio.
- [ ] Add summary by domain and split.
- [ ] Add plots for repeated tool result concentration and duplicate success plus validator failure.
- [ ] Add plots for effective novelty mass by stress family and redundancy scores by relation type.
- [ ] Test metrics on hand-built fixture rows with known expected values.

### Task 11: Documentation And Reproducibility

**Files:**

- Modify: `experiments/06-29/README.md`
- Create: `experiments/06-29/docs/runbook.md`
- Modify: `README.md`

- [ ] Document where to place Tau-Bench raw files.
- [ ] Document fixture command and full command.
- [ ] Document expected outputs.
- [ ] Document limitations: fixture first, no real Tau-Bench files committed, frozen encoder first, no transformer fine-tuning by default.
- [ ] Document the difference between hard communities and relation-graph soft fusion.
- [ ] Add acceptance criteria and known risks.

## Acceptance Criteria

- `make test` passes.
- A Tau-Bench fixture run produces base graphs, stress graphs, fusion records, metrics, plots, and reports.
- The fixture path can run offline with a fake/hashing encoder, while the full path supports a real frozen 512-dim SentenceTransformer encoder.
- Naive EDL concentration increases with duplicated tool-result count.
- Hard-community oracle corrected EDL concentration stays flat under duplicate tool results.
- Soft relation-graph oracle corrected EDL concentration stays approximately flat under duplicate and derivative evidence.
- Soft relation-graph learned corrected EDL approximates oracle relation-graph corrected EDL on held-out fixture templates.
- Corrected EDL concentration increases for independent tool/state/validator support.
- Corrected fusion preserves policy refute and final validator failure under duplicate success evidence.
- Multi-parent summaries receive multiple incoming relation edges and contribute less mass than independent evidence.
- Learned relation records report relation probabilities, direction, redundancy score, independent conflict score, and legacy same-community labels.
- The run writes all outputs under `experiments/06-29/outputs/tau_bench_fusion`.

## Risks

- Tau-Bench raw formats may differ by release or local export.
- If only final success labels are available, node-level EDL labels will need heuristic supervision.
- The current hard-community fusion may over-collapse repeated same-entity states that show meaningful field changes over time.
- Soft relation fusion can under-count evidence if the relation estimator assigns high redundancy to genuinely independent evidence.
- Soft relation fusion can over-count evidence if duplicates receive low redundancy scores.
- A frozen text encoder improves semantic features but does not by itself solve provenance; provenance and trace metadata must remain first-class features.
- A learned relation model trained only on stress metadata will not prove real dependency inference; held-out domain/template testing is mandatory.
- Full SentenceTransformer runs may require local model weights or network access for initial download; tests must not depend on that path.

## Self-Review

- Spec coverage: the plan covers data loading, graph construction, stress generation, 512-dim text encoding, oracle relation graphs, learned relation estimation, EDL labels, soft relation-graph fusion, hard-community baselines, metrics, outputs, and docs.
- Placeholder scan: no placeholder implementation tasks are intentionally left blank.
- Type consistency: graph fields follow the existing `GraphRecord` schema, proposed Tau-Bench node types are explicitly listed in this plan, and new relation outputs are named consistently as dependency-relation records.
- Scope: this plan is intentionally Tau-Bench-only and does not include WebArena or SWE-agent trajectories.
