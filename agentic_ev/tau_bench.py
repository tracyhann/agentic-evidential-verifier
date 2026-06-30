from __future__ import annotations

import ast
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List


@dataclass(frozen=True)
class TauBenchToolCall:
    call_id: str
    name: str
    arguments: Dict[str, Any]


@dataclass(frozen=True)
class TauBenchToolResult:
    tool_call_id: str
    name: str
    content: str


@dataclass(frozen=True)
class TauBenchTrajectoryTurn:
    role: str
    content: str
    tool_calls: List[TauBenchToolCall] = field(default_factory=list)
    tool_result: TauBenchToolResult | None = None


@dataclass(frozen=True)
class TauBenchTask:
    task_id: str
    instruction: str
    actions: List[Dict[str, Any]] = field(default_factory=list)
    raw: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TauBenchRecord:
    domain: str
    task_id: str
    instruction: str
    reward: float
    trajectory: List[TauBenchTrajectoryTurn]
    policy_text: str
    database: Dict[str, Any]
    task: TauBenchTask
    raw_trajectory: Dict[str, Any] = field(default_factory=dict)


def load_tau_bench_records(
    root: str | Path,
    *,
    domains: Iterable[str] = ("retail", "airline"),
    trajectory_files: Dict[str, str] | None = None,
    limit: int | None = None,
) -> List[TauBenchRecord]:
    root_path = Path(root)
    records: List[TauBenchRecord] = []
    trajectory_files = trajectory_files or {}
    for domain in domains:
        domain_path = root_path / domain
        tasks = _load_tasks(domain_path)
        policy_text = _load_policy_text(domain_path)
        database = _load_database(domain_path)
        trajectory_path = _resolve_trajectory_path(
            root_path, domain_path, domain, trajectory_files.get(domain)
        )
        trajectories = _load_json(trajectory_path)
        if isinstance(trajectories, dict):
            trajectories = trajectories.get("trajectories") or trajectories.get("data") or []
        for row in trajectories:
            task_id = str(_first_present(row, "task_id", "id", "task_index"))
            if task_id not in tasks:
                continue
            task = tasks[task_id]
            records.append(
                TauBenchRecord(
                    domain=domain,
                    task_id=task_id,
                    instruction=task.instruction,
                    reward=float(row.get("reward", row.get("score", 0.0))),
                    trajectory=_parse_trajectory(row.get("traj") or row.get("trajectory") or []),
                    policy_text=policy_text,
                    database=database,
                    task=task,
                    raw_trajectory=dict(row),
                )
            )
            if limit is not None and len(records) >= limit:
                return records
    return records


def _load_tasks(domain_path: Path) -> Dict[str, TauBenchTask]:
    for name in ("tasks.json", "tasks.py"):
        path = domain_path / name
        if not path.exists():
            continue
        raw_tasks = _load_python_or_json_tasks(path)
        tasks = {}
        for index, row in enumerate(raw_tasks):
            if not isinstance(row, dict):
                continue
            task_id = str(_first_present(row, "id", "task_id", default=index))
            instruction = str(
                row.get("instruction")
                or row.get("user_instruction")
                or row.get("intent")
                or row.get("goal")
                or ""
            )
            tasks[task_id] = TauBenchTask(
                task_id=task_id,
                instruction=instruction,
                actions=list(row.get("actions") or row.get("expected_actions") or []),
                raw=dict(row),
            )
        return tasks
    raise FileNotFoundError(f"missing tasks.json or tasks.py in {domain_path}")


def _load_policy_text(domain_path: Path) -> str:
    for name in ("policy.md", "policy.txt", "wiki.md", "wiki.txt"):
        path = domain_path / name
        if path.exists():
            return path.read_text(encoding="utf-8")
    return ""


def _load_database(domain_path: Path) -> Dict[str, Any]:
    database: Dict[str, Any] = {}
    json_paths = list(domain_path.glob("*.json")) + list((domain_path / "data").glob("*.json"))
    for path in sorted(json_paths):
        if path.name in {"tasks.json", "historical_trajectories.json", "trajectories.json"}:
            continue
        database[path.stem] = _load_json(path)
    return database


def _resolve_trajectory_path(
    root_path: Path, domain_path: Path, domain: str, configured: str | None
) -> Path:
    candidates = []
    if configured:
        configured_path = Path(configured)
        candidates.extend(
            [
                configured_path,
                domain_path / configured,
                root_path / configured,
            ]
        )
    candidates.extend(
        [
            domain_path / "historical_trajectories.json",
            domain_path / "trajectories.json",
            root_path / "historical_trajectories" / f"gpt-4o-{domain}.json",
            root_path / f"gpt-4o-{domain}.json",
        ]
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"missing trajectory file for Tau-Bench domain {domain}")


def _load_python_or_json_tasks(path: Path) -> List[Dict[str, Any]]:
    if path.suffix == ".json":
        data = _load_json(path)
        return list(data.get("tasks", data) if isinstance(data, dict) else data)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id.lower() in {"tasks", "task_list"}:
                    return list(ast.literal_eval(node.value))
    raise ValueError(f"could not find TASKS assignment in {path}")


def _parse_trajectory(raw_turns: List[Dict[str, Any]]) -> List[TauBenchTrajectoryTurn]:
    turns: List[TauBenchTrajectoryTurn] = []
    for turn in raw_turns:
        role = str(turn.get("role") or turn.get("type") or "")
        content = _stringify_content(turn.get("content", ""))
        tool_calls = [_parse_tool_call(call) for call in turn.get("tool_calls") or []]
        tool_result = None
        if role == "tool" or turn.get("tool_call_id"):
            tool_result = TauBenchToolResult(
                tool_call_id=str(turn.get("tool_call_id") or turn.get("id") or ""),
                name=str(turn.get("name") or turn.get("tool_name") or ""),
                content=content,
            )
        turns.append(
            TauBenchTrajectoryTurn(
                role=role,
                content=content,
                tool_calls=tool_calls,
                tool_result=tool_result,
            )
        )
    return turns


def _parse_tool_call(raw: Dict[str, Any]) -> TauBenchToolCall:
    function = raw.get("function") or {}
    arguments = function.get("arguments", raw.get("arguments", {}))
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            arguments = {"raw": arguments}
    return TauBenchToolCall(
        call_id=str(raw.get("id") or raw.get("tool_call_id") or ""),
        name=str(function.get("name") or raw.get("name") or ""),
        arguments=dict(arguments or {}),
    )


def _stringify_content(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, sort_keys=True)


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _first_present(data: Dict[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in data and data[key] is not None:
            return data[key]
    return default
