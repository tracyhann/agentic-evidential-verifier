from pathlib import Path


FIXTURE_ROOT = Path("tests/fixtures/tau_bench")


def test_tau_bench_loader_reads_tasks_policy_database_and_trajectories():
    from agentic_ev.tau_bench import load_tau_bench_records

    records = load_tau_bench_records(FIXTURE_ROOT, domains=["retail"])

    assert [record.task_id for record in records] == ["1", "2"]
    assert records[0].domain == "retail"
    assert records[0].instruction.startswith("Cancel order ORDER-1")
    assert records[0].reward == 1.0
    assert records[1].reward == 0.0
    assert "Orders may be canceled" in records[0].policy_text
    assert "orders" in records[0].database
    assert records[0].trajectory[1].tool_calls[0].name == "get_order"
    assert records[0].trajectory[2].tool_result.name == "get_order"


def test_tau_bench_loader_supports_common_historical_trajectory_shape():
    from agentic_ev.tau_bench import load_tau_bench_records

    records = load_tau_bench_records(FIXTURE_ROOT, domains=["retail"])

    success = records[0]
    assert success.trajectory[1].role == "assistant"
    assert success.trajectory[1].tool_calls[0].arguments == {"order_id": "ORDER-1"}
    assert success.trajectory[2].role == "tool"
    assert success.trajectory[2].tool_result.tool_call_id == "call_1"
