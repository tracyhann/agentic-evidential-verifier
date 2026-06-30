from pathlib import Path
from dataclasses import replace

from agentic_ev.schema import validate_graph_record


FIXTURE_ROOT = Path("tests/fixtures/tau_bench")


def test_tau_bench_adapter_converts_record_to_valid_graph():
    from agentic_ev.tau_bench import load_tau_bench_records
    from agentic_ev.tau_bench_adapter import TauBenchAdapter

    record = load_tau_bench_records(FIXTURE_ROOT, domains=["retail"])[0]
    graph = TauBenchAdapter().record_to_graph(record)

    assert graph.example_id == "tau-retail-1"
    assert graph.target.target_type == "task_success_claim"
    assert graph.target.gold_label == "support"
    assert graph.labels["domain"] == "retail"
    assert graph.metadata["source_dataset"] == "tau_bench"
    assert {node.node_type for node in graph.evidence_nodes} >= {
        "UserInstruction",
        "AgentMessage",
        "ToolCall",
        "ToolResult",
        "PolicyClause",
        "DatabaseBeforeState",
        "FinalValidatorResult",
    }
    assert any(edge.edge_type == "calls" for edge in graph.provenance_edges)
    assert any(edge.edge_type == "returns" for edge in graph.provenance_edges)
    assert any(edge.edge_type == "validated_by" for edge in graph.provenance_edges)
    assert validate_graph_record(graph) == []


def test_tau_bench_adapter_marks_failed_trajectory_as_refute():
    from agentic_ev.tau_bench import load_tau_bench_records
    from agentic_ev.tau_bench_adapter import TauBenchAdapter

    record = load_tau_bench_records(FIXTURE_ROOT, domains=["retail"])[1]
    graph = TauBenchAdapter().record_to_graph(record)

    validator = next(
        node for node in graph.evidence_nodes if node.node_type == "FinalValidatorResult"
    )
    assert graph.target.gold_label == "refute"
    assert validator.stance_label == "refutes"


def test_tau_bench_adapter_preserves_empty_tool_results_as_explicit_observations():
    from agentic_ev.tau_bench import load_tau_bench_records
    from agentic_ev.tau_bench_adapter import TauBenchAdapter

    record = load_tau_bench_records(FIXTURE_ROOT, domains=["retail"])[0]
    trajectory = list(record.trajectory)
    tool_turn_index = next(
        index for index, turn in enumerate(trajectory) if turn.tool_result is not None
    )
    tool_result = trajectory[tool_turn_index].tool_result
    trajectory[tool_turn_index] = replace(
        trajectory[tool_turn_index],
        content="",
        tool_result=replace(tool_result, content=""),
    )
    graph = TauBenchAdapter().record_to_graph(replace(record, trajectory=trajectory))

    tool_node = next(node for node in graph.evidence_nodes if node.node_type == "ToolResult")
    assert tool_node.content == "<empty tool result>"
    assert validate_graph_record(graph) == []
