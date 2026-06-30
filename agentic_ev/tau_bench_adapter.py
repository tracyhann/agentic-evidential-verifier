from __future__ import annotations

import json
from typing import List

from agentic_ev.schema import (
    CandidateSupportEdge,
    EvidenceNode,
    GraphRecord,
    ProvenanceEdge,
    Target,
)
from agentic_ev.tau_bench import TauBenchRecord


class TauBenchAdapter:
    def record_to_graph(self, record: TauBenchRecord) -> GraphRecord:
        target = Target(
            target_id=f"target-{record.domain}-{record.task_id}",
            target_type="task_success_claim",
            content=(
                "The agent successfully completed the user request while obeying "
                f"domain policy: {record.instruction}"
            ),
            gold_label="support" if record.reward >= 1.0 else "refute",
        )
        nodes: List[EvidenceNode] = []
        candidate_edges: List[CandidateSupportEdge] = []
        provenance_edges: List[ProvenanceEdge] = []

        instruction = EvidenceNode(
            node_id=f"{record.domain}-{record.task_id}-user-instruction",
            node_type="UserInstruction",
            content=record.instruction,
            source_id=record.domain,
            document_id=f"task-{record.task_id}",
            chunk_id="instruction",
            stance_label="supports",
            metadata={
                "domain": record.domain,
                "task_id": record.task_id,
                "turn_index": -1,
            },
        )
        nodes.append(instruction)

        if record.policy_text:
            policy = EvidenceNode(
                node_id=f"{record.domain}-{record.task_id}-policy",
                node_type="PolicyClause",
                content=record.policy_text,
                source_id=record.domain,
                document_id="policy",
                chunk_id="policy",
                stance_label="mentions",
                metadata={"domain": record.domain, "task_id": record.task_id},
            )
            nodes.append(policy)
        else:
            policy = None

        if record.database:
            db_node = EvidenceNode(
                node_id=f"{record.domain}-{record.task_id}-db-before",
                node_type="DatabaseBeforeState",
                content=json.dumps(record.database, sort_keys=True)[:8000],
                source_id=record.domain,
                document_id="database",
                chunk_id="before",
                stance_label="mentions",
                metadata={"domain": record.domain, "task_id": record.task_id},
            )
            nodes.append(db_node)
        else:
            db_node = None

        tool_call_by_id = {}
        last_agent_id = None
        last_tool_result_id = None
        for turn_index, turn in enumerate(record.trajectory):
            if turn.role == "assistant":
                agent_node = EvidenceNode(
                    node_id=f"{record.domain}-{record.task_id}-turn-{turn_index}-assistant",
                    node_type="AgentMessage",
                    content=turn.content or "Assistant tool action.",
                    source_id=record.domain,
                    document_id=f"trajectory-{record.task_id}",
                    chunk_id=str(turn_index),
                    stance_label="supports",
                    metadata={
                        "domain": record.domain,
                        "task_id": record.task_id,
                        "turn_index": turn_index,
                    },
                )
                nodes.append(agent_node)
                last_agent_id = agent_node.node_id
                for call_index, call in enumerate(turn.tool_calls):
                    call_node = EvidenceNode(
                        node_id=(
                            f"{record.domain}-{record.task_id}-turn-{turn_index}"
                            f"-tool-call-{call_index}"
                        ),
                        node_type="ToolCall",
                        content=json.dumps(
                            {"name": call.name, "arguments": call.arguments},
                            sort_keys=True,
                        ),
                        source_id=record.domain,
                        document_id=f"tool-call-{call.name}",
                        chunk_id=str(turn_index),
                        stance_label="supports",
                        metadata={
                            "domain": record.domain,
                            "task_id": record.task_id,
                            "turn_index": turn_index,
                            "tool_name": call.name,
                            "tool_call_id": call.call_id,
                            "entity_id": _first_entity_id(call.arguments),
                        },
                    )
                    nodes.append(call_node)
                    tool_call_by_id[call.call_id] = call_node.node_id
                    provenance_edges.append(
                        ProvenanceEdge(agent_node.node_id, call_node.node_id, "calls")
                    )
                    if policy is not None:
                        provenance_edges.append(
                            ProvenanceEdge(policy.node_id, call_node.node_id, "constrained_by_policy")
                        )
                    if db_node is not None:
                        provenance_edges.append(
                            ProvenanceEdge(db_node.node_id, call_node.node_id, "reads_state")
                        )
            elif turn.role == "user":
                user_node = EvidenceNode(
                    node_id=f"{record.domain}-{record.task_id}-turn-{turn_index}-user",
                    node_type="UserInstruction",
                    content=turn.content,
                    source_id=record.domain,
                    document_id=f"trajectory-{record.task_id}",
                    chunk_id=str(turn_index),
                    stance_label="supports",
                    metadata={
                        "domain": record.domain,
                        "task_id": record.task_id,
                        "turn_index": turn_index,
                    },
                )
                nodes.append(user_node)
            elif turn.tool_result is not None:
                tool_result = turn.tool_result
                result_node = EvidenceNode(
                    node_id=f"{record.domain}-{record.task_id}-turn-{turn_index}-tool-result",
                    node_type="ToolResult",
                    content=_nonempty(tool_result.content, "<empty tool result>"),
                    source_id=record.domain,
                    document_id=f"tool-result-{tool_result.name}",
                    chunk_id=str(turn_index),
                    stance_label="supports",
                    metadata={
                        "domain": record.domain,
                        "task_id": record.task_id,
                        "turn_index": turn_index,
                        "tool_name": tool_result.name,
                        "tool_call_id": tool_result.tool_call_id,
                    },
                )
                nodes.append(result_node)
                last_tool_result_id = result_node.node_id
                call_node_id = tool_call_by_id.get(tool_result.tool_call_id)
                if call_node_id:
                    provenance_edges.append(
                        ProvenanceEdge(call_node_id, result_node.node_id, "returns")
                    )
                if db_node is not None:
                    provenance_edges.append(
                        ProvenanceEdge(db_node.node_id, result_node.node_id, "reads_state")
                    )
            elif turn.content:
                nodes.append(
                    EvidenceNode(
                        node_id=f"{record.domain}-{record.task_id}-turn-{turn_index}-{turn.role}",
                        node_type="AgentMessage",
                        content=turn.content,
                        source_id=record.domain,
                        document_id=f"trajectory-{record.task_id}",
                        chunk_id=str(turn_index),
                        stance_label="mentions",
                        metadata={
                            "domain": record.domain,
                            "task_id": record.task_id,
                            "turn_index": turn_index,
                        },
                    )
                )

        validator = EvidenceNode(
            node_id=f"{record.domain}-{record.task_id}-validator",
            node_type="FinalValidatorResult",
            content=f"Tau-Bench final reward: {record.reward}",
            source_id=record.domain,
            document_id=f"validator-{record.task_id}",
            chunk_id="final",
            stance_label="supports" if record.reward >= 1.0 else "refutes",
            metadata={
                "domain": record.domain,
                "task_id": record.task_id,
                "reward": record.reward,
                "validator": "tau_bench_reward",
            },
        )
        nodes.append(validator)
        for parent_id in [last_tool_result_id, last_agent_id]:
            if parent_id:
                provenance_edges.append(ProvenanceEdge(parent_id, validator.node_id, "validated_by"))

        for node in nodes:
            edge_type = {
                "supports": "supports",
                "refutes": "refutes",
                "insufficient_for": "insufficient_for",
                "conflicting": "conflicting",
            }.get(node.stance_label, "mentions")
            candidate_edges.append(CandidateSupportEdge(node.node_id, target.target_id, edge_type))

        return GraphRecord(
            example_id=f"tau-{record.domain}-{record.task_id}",
            target=target,
            evidence_nodes=nodes,
            candidate_support_edges=candidate_edges,
            provenance_edges=provenance_edges,
            labels={
                "gold_label": target.gold_label,
                "split": "train",
                "domain": record.domain,
                "reward": record.reward,
            },
            metadata={
                "source_dataset": "tau_bench",
                "domain": record.domain,
                "task_id": record.task_id,
                "trajectory_turns": len(record.trajectory),
            },
        )


def _first_entity_id(arguments: dict) -> str | None:
    for key in ("order_id", "user_id", "reservation_id", "flight_id", "id"):
        if key in arguments:
            return str(arguments[key])
    return None


def _nonempty(value: str, fallback: str) -> str:
    value = str(value)
    return value if value.strip() else fallback
