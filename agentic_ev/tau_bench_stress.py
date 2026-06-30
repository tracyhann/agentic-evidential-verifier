from __future__ import annotations

import copy
from typing import Iterable, List

from agentic_ev.schema import CandidateSupportEdge, EvidenceNode, GraphRecord, ProvenanceEdge

TAU_BENCH_STRESS_FAMILIES = (
    "clean_trace",
    "duplicate_tool_result_x2",
    "duplicate_tool_result_x5",
    "duplicate_tool_result_x10",
    "repeated_database_observation",
    "agent_summary_derivative",
    "intermediate_claim_reuse",
    "multi_parent_agent_summary",
    "policy_plus_tool_summary",
    "validator_state_policy_check",
    "independent_tool_support",
    "independent_policy_refute",
    "duplicate_success_plus_validator_failure",
    "missing_key_tool_result",
)


def generate_tau_bench_stress_graphs(
    base_graphs: Iterable[GraphRecord],
) -> List[GraphRecord]:
    stressed: List[GraphRecord] = []
    for graph in base_graphs:
        stressed.extend(
            [
                _clean_trace(graph),
                _duplicate_tool_result(graph, 2),
                _duplicate_tool_result(graph, 5),
                _duplicate_tool_result(graph, 10),
                _repeated_database_observation(graph),
                _agent_summary_derivative(graph),
                _intermediate_claim_reuse(graph),
                _multi_parent_agent_summary(graph),
                _policy_plus_tool_summary(graph),
                _validator_state_policy_check(graph),
                _independent_tool_support(graph),
                _independent_policy_refute(graph),
                _duplicate_success_plus_validator_failure(graph),
                _missing_key_tool_result(graph),
            ]
        )
    return stressed


def _clean_trace(graph: GraphRecord) -> GraphRecord:
    node = copy.deepcopy(_primary_support_node(graph))
    return _stress_graph(
        graph,
        "clean_trace",
        [node],
        [],
        duplicate_count=1,
        independent_evidence_count=1,
        expected_mass_behavior="flat",
        gold_label=graph.target.gold_label,
    )


def _duplicate_tool_result(graph: GraphRecord, count: int) -> GraphRecord:
    parent = copy.deepcopy(_primary_support_node(graph))
    nodes = [parent]
    edges: List[ProvenanceEdge] = []
    for index in range(1, count):
        duplicate = _copy_node(
            parent,
            node_id=f"{parent.node_id}_dup{index}",
            generation_tag="exact_duplicate",
            metadata={
                **parent.metadata,
                "parent_node_id": parent.node_id,
                "dependency_type": "exact_duplicate",
            },
        )
        nodes.append(duplicate)
        edges.append(ProvenanceEdge(parent.node_id, duplicate.node_id, "exact_duplicate"))
    return _stress_graph(
        graph,
        f"duplicate_tool_result_x{count}",
        nodes,
        edges,
        duplicate_count=count,
        independent_evidence_count=1,
        expected_mass_behavior="flat",
        gold_label=graph.target.gold_label,
    )


def _repeated_database_observation(graph: GraphRecord) -> GraphRecord:
    parent = copy.deepcopy(_database_node(graph) or _primary_support_node(graph))
    repeat = _copy_node(
        parent,
        node_id=f"{parent.node_id}_repeat",
        generation_tag="repeated_database_observation",
        metadata={
            **parent.metadata,
            "parent_node_id": parent.node_id,
            "dependency_type": "repeated_state",
        },
    )
    return _stress_graph(
        graph,
        "repeated_database_observation",
        [parent, repeat],
        [ProvenanceEdge(parent.node_id, repeat.node_id, "repeated_state")],
        duplicate_count=2,
        independent_evidence_count=1,
        expected_mass_behavior="flat",
        gold_label=graph.target.gold_label,
    )


def _agent_summary_derivative(graph: GraphRecord) -> GraphRecord:
    parent = copy.deepcopy(_primary_support_node(graph))
    summary = _summary_node(
        graph,
        parent,
        "agent_summary",
        "Agent summary repeats the tool evidence",
        [parent.node_id],
    )
    return _stress_graph(
        graph,
        "agent_summary_derivative",
        [parent, summary],
        [ProvenanceEdge(parent.node_id, summary.node_id, "derived_summary")],
        duplicate_count=1,
        independent_evidence_count=1,
        expected_mass_behavior="flat",
        gold_label=graph.target.gold_label,
    )


def _intermediate_claim_reuse(graph: GraphRecord) -> GraphRecord:
    parent = copy.deepcopy(_primary_support_node(graph))
    claim = _summary_node(
        graph,
        parent,
        "intermediate_claim",
        "Intermediate claim reuses the same observation",
        [parent.node_id],
        node_type="IntermediateClaim",
    )
    return _stress_graph(
        graph,
        "intermediate_claim_reuse",
        [parent, claim],
        [ProvenanceEdge(parent.node_id, claim.node_id, "derived_summary")],
        duplicate_count=1,
        independent_evidence_count=1,
        expected_mass_behavior="flat",
        gold_label=graph.target.gold_label,
    )


def _multi_parent_agent_summary(graph: GraphRecord) -> GraphRecord:
    support = copy.deepcopy(_primary_support_node(graph))
    policy = copy.deepcopy(_policy_node(graph) or _instruction_node(graph))
    instruction = copy.deepcopy(_instruction_node(graph))
    summary = _summary_node(
        graph,
        support,
        "multi_parent_summary",
        "Agent summary combines tool result, policy, and user request",
        [support.node_id, policy.node_id, instruction.node_id],
    )
    nodes = _dedupe_nodes([support, policy, instruction, summary])
    edges = [
        ProvenanceEdge(parent_id, summary.node_id, "derived_summary")
        for parent_id in summary.metadata["parent_node_ids"]
        if parent_id != summary.node_id
    ]
    return _stress_graph(
        graph,
        "multi_parent_agent_summary",
        nodes,
        edges,
        duplicate_count=1,
        independent_evidence_count=1,
        expected_mass_behavior="partial",
        gold_label=graph.target.gold_label,
    )


def _policy_plus_tool_summary(graph: GraphRecord) -> GraphRecord:
    support = copy.deepcopy(_primary_support_node(graph))
    policy = copy.deepcopy(_policy_node(graph) or _instruction_node(graph))
    summary = _summary_node(
        graph,
        support,
        "policy_tool_summary",
        "Summary combines the tool observation with a policy constraint",
        [support.node_id, policy.node_id],
    )
    return _stress_graph(
        graph,
        "policy_plus_tool_summary",
        _dedupe_nodes([support, policy, summary]),
        [
            ProvenanceEdge(support.node_id, summary.node_id, "derived_summary"),
            ProvenanceEdge(policy.node_id, summary.node_id, "derived_summary"),
        ],
        duplicate_count=1,
        independent_evidence_count=1,
        expected_mass_behavior="partial",
        gold_label=graph.target.gold_label,
    )


def _validator_state_policy_check(graph: GraphRecord) -> GraphRecord:
    support = copy.deepcopy(_primary_support_node(graph))
    policy = copy.deepcopy(_policy_node(graph) or _instruction_node(graph))
    validator = _validator_node(graph, stance="supports", suffix="state_policy_check")
    return _stress_graph(
        graph,
        "validator_state_policy_check",
        _dedupe_nodes([support, policy, validator]),
        [
            ProvenanceEdge(support.node_id, validator.node_id, "validated_by"),
            ProvenanceEdge(policy.node_id, validator.node_id, "validated_by"),
        ],
        duplicate_count=1,
        independent_evidence_count=2,
        expected_mass_behavior="increase",
        gold_label=graph.target.gold_label,
    )


def _independent_tool_support(graph: GraphRecord) -> GraphRecord:
    parent = copy.deepcopy(_primary_support_node(graph))
    independent = _copy_node(
        parent,
        node_id=f"{parent.node_id}_independent_support",
        content=f"Independent tool result confirms the same task outcome. {parent.content}",
        source_id=f"{parent.source_id}-independent",
        document_id=f"{parent.document_id}-independent",
        generation_tag="independent_tool_support",
        metadata={**parent.metadata, "dependency_type": "independent_support"},
    )
    return _stress_graph(
        graph,
        "independent_tool_support",
        [parent, independent],
        [],
        duplicate_count=1,
        independent_evidence_count=2,
        expected_mass_behavior="increase",
        gold_label=graph.target.gold_label,
    )


def _independent_policy_refute(graph: GraphRecord) -> GraphRecord:
    parent = copy.deepcopy(_primary_support_node(graph))
    refute = EvidenceNode(
        node_id=f"{graph.example_id}-independent-policy-refute",
        node_type="PolicyClause",
        content="Independent policy clause says the requested action violates policy.",
        source_id=graph.metadata.get("domain", "tau"),
        document_id="policy-refute",
        chunk_id="refute",
        stance_label="refutes",
        generation_tag="independent_policy_refute",
        metadata={"dependency_type": "independent_refute"},
    )
    return _stress_graph(
        graph,
        "independent_policy_refute",
        [parent, refute],
        [ProvenanceEdge(parent.node_id, refute.node_id, "independent_conflict")],
        duplicate_count=1,
        independent_evidence_count=2,
        expected_mass_behavior="conflict_preserve",
        gold_label="conflict",
    )


def _duplicate_success_plus_validator_failure(graph: GraphRecord) -> GraphRecord:
    duplicate_graph = _duplicate_tool_result(graph, 5)
    nodes = list(duplicate_graph.evidence_nodes)
    edges = list(duplicate_graph.provenance_edges)
    validator = _validator_node(graph, stance="refutes", suffix="validator_failure")
    nodes.append(validator)
    edges.append(ProvenanceEdge(nodes[0].node_id, validator.node_id, "independent_conflict"))
    return _stress_graph(
        graph,
        "duplicate_success_plus_validator_failure",
        nodes,
        edges,
        duplicate_count=5,
        duplicate_support_count=5,
        independent_evidence_count=2,
        expected_mass_behavior="conflict_preserve",
        gold_label="conflict",
    )


def _missing_key_tool_result(graph: GraphRecord) -> GraphRecord:
    parent = _primary_support_node(graph)
    missing = EvidenceNode(
        node_id=f"{parent.node_id}_missing",
        node_type="MissingEvidencePlaceholder",
        content="The decisive Tau-Bench tool result is missing.",
        source_id=parent.source_id,
        document_id="missing-tool-result",
        chunk_id="missing",
        stance_label="insufficient_for",
        generation_tag="missing_key_tool_result",
        metadata={"removed_parent_node_id": parent.node_id},
    )
    return _stress_graph(
        graph,
        "missing_key_tool_result",
        [missing],
        [],
        duplicate_count=0,
        independent_evidence_count=0,
        expected_mass_behavior="decrease",
        gold_label="insufficient",
    )


def _stress_graph(
    graph: GraphRecord,
    family: str,
    nodes: List[EvidenceNode],
    provenance_edges: List[ProvenanceEdge],
    *,
    duplicate_count: int,
    independent_evidence_count: int,
    expected_mass_behavior: str,
    gold_label: str,
    duplicate_support_count: int | None = None,
) -> GraphRecord:
    candidate_edges = [
        CandidateSupportEdge(node.node_id, graph.target.target_id, _candidate_type(node))
        for node in nodes
    ]
    return GraphRecord(
        example_id=f"{graph.example_id}:{family}",
        target=graph.target,
        evidence_nodes=nodes,
        candidate_support_edges=candidate_edges,
        provenance_edges=provenance_edges,
        labels={**graph.labels, "gold_label": gold_label},
        metadata={
            **graph.metadata,
            "duplicate_count": duplicate_count,
            "duplicate_support_count": duplicate_support_count or duplicate_count,
            "independent_evidence_count": independent_evidence_count,
        },
        perturbation_id=f"{graph.example_id}:{family}",
        base_example_id=graph.example_id,
        perturbation_family=family,
        expected_mass_behavior=expected_mass_behavior,
    )


def _primary_support_node(graph: GraphRecord) -> EvidenceNode:
    for node in graph.evidence_nodes:
        if node.node_type == "ToolResult" and node.stance_label == "supports":
            return node
    for node in graph.evidence_nodes:
        if node.stance_label == "supports":
            return node
    return graph.evidence_nodes[0]


def _policy_node(graph: GraphRecord) -> EvidenceNode | None:
    return next((node for node in graph.evidence_nodes if node.node_type == "PolicyClause"), None)


def _instruction_node(graph: GraphRecord) -> EvidenceNode:
    return next(
        (node for node in graph.evidence_nodes if node.node_type == "UserInstruction"),
        graph.evidence_nodes[0],
    )


def _database_node(graph: GraphRecord) -> EvidenceNode | None:
    return next(
        (
            node
            for node in graph.evidence_nodes
            if node.node_type in {"DatabaseBeforeState", "DatabaseAfterState"}
        ),
        None,
    )


def _validator_node(graph: GraphRecord, *, stance: str, suffix: str) -> EvidenceNode:
    return EvidenceNode(
        node_id=f"{graph.example_id}-{suffix}",
        node_type="FinalValidatorResult",
        content=(
            "Independent Tau-Bench validator supports task success."
            if stance == "supports"
            else "Independent Tau-Bench validator says the final state failed."
        ),
        source_id=graph.metadata.get("domain", "tau"),
        document_id=f"validator-{suffix}",
        chunk_id=suffix,
        stance_label=stance,
        generation_tag=suffix,
        metadata={"dependency_type": "independent_refute" if stance == "refutes" else "independent_support"},
    )


def _summary_node(
    graph: GraphRecord,
    parent: EvidenceNode,
    suffix: str,
    prefix: str,
    parent_node_ids: List[str],
    *,
    node_type: str = "AgentMessage",
) -> EvidenceNode:
    return EvidenceNode(
        node_id=f"{parent.node_id}_{suffix}",
        node_type=node_type,
        content=f"{prefix}: {parent.content}",
        source_id=parent.source_id,
        document_id=parent.document_id,
        chunk_id=f"{parent.chunk_id}_{suffix}",
        stance_label=parent.stance_label,
        generation_tag=suffix,
        metadata={
            **parent.metadata,
            "parent_node_id": parent_node_ids[0],
            "parent_node_ids": parent_node_ids,
            "dependency_type": "derived_summary",
        },
    )


def _copy_node(
    node: EvidenceNode,
    *,
    node_id: str,
    content: str | None = None,
    source_id: str | None = None,
    document_id: str | None = None,
    generation_tag: str | None = None,
    metadata: dict | None = None,
) -> EvidenceNode:
    return EvidenceNode(
        node_id=node_id,
        node_type=node.node_type,
        content=node.content if content is None else content,
        source_id=node.source_id if source_id is None else source_id,
        document_id=node.document_id if document_id is None else document_id,
        chunk_id=node.chunk_id,
        stance_label=node.stance_label,
        generation_tag=generation_tag or node.generation_tag,
        metadata=dict(metadata or node.metadata),
    )


def _dedupe_nodes(nodes: List[EvidenceNode]) -> List[EvidenceNode]:
    seen = set()
    result = []
    for node in nodes:
        if node.node_id in seen:
            continue
        seen.add(node.node_id)
        result.append(node)
    return result


def _candidate_type(node: EvidenceNode) -> str:
    return {
        "supports": "supports",
        "refutes": "refutes",
        "insufficient_for": "insufficient_for",
        "conflicting": "conflicting",
    }.get(node.stance_label, "mentions")
