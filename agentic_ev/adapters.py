from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, List

from agentic_ev.data import make_base_graphs
from agentic_ev.schema import (
    CandidateSupportEdge,
    EvidenceNode,
    GraphRecord,
    Target,
)


class AdapterNotImplemented(NotImplementedError):
    """Raised by real-data adapter placeholders that are not wired yet."""


class RealDataMissingError(FileNotFoundError):
    """Raised when a requested local real dataset file is absent."""


class RealDataFormatError(ValueError):
    """Raised when a local real dataset row cannot be converted."""


class BaseGraphAdapter:
    source_name = "base"

    def load_base_graphs(self) -> List[GraphRecord]:
        raise NotImplementedError


@dataclass(frozen=True)
class SyntheticGraphAdapter(BaseGraphAdapter):
    count: int = 300
    seed: int = 20260625

    source_name = "synthetic_initial_minimal"

    def load_base_graphs(self) -> List[GraphRecord]:
        return make_base_graphs(count=self.count, seed=self.seed)


@dataclass(frozen=True)
class _LocalRealDataAdapter(BaseGraphAdapter):
    path: str
    split: str = "train"
    limit: int | None = None

    def load_base_graphs(self) -> List[GraphRecord]:
        rows = _read_records(Path(self.path))
        if self.limit is not None:
            rows = rows[: self.limit]
        graphs = []
        skipped_errors = []
        for row_index, row in enumerate(rows):
            if not row:
                continue
            try:
                graphs.append(self._row_to_graph(row, row_index))
            except RealDataFormatError as exc:
                skipped_errors.append(f"row {row_index}: {exc}")
        if not graphs:
            detail = ""
            if skipped_errors:
                detail = f"; skipped malformed rows: {'; '.join(skipped_errors[:5])}"
            raise RealDataFormatError(
                f"{self.source_name} produced no graph records{detail}"
            )
        return graphs

    def _row_to_graph(self, row: dict[str, Any], row_index: int) -> GraphRecord:
        raise NotImplementedError

    def _graph(
        self,
        *,
        example_id: str,
        claim: str,
        gold_label: str,
        evidence_nodes: List[EvidenceNode],
        raw_row: dict[str, Any],
    ) -> GraphRecord:
        target = Target(
            target_id=f"{self.source_name.lower()}_{example_id}",
            target_type="claim",
            content=claim,
            gold_label=gold_label,
        )
        if not evidence_nodes:
            evidence_nodes = [
                EvidenceNode(
                    node_id=f"{target.target_id}_missing_e0",
                    node_type="MissingEvidencePlaceholder",
                    content="No evidence text was available in the local dataset row.",
                    source_id=self.source_name,
                    document_id=f"{example_id}_missing",
                    chunk_id="0",
                    stance_label="insufficient_for",
                    generation_tag="real_missing_evidence",
                    metadata={"source_dataset": self.source_name},
                )
            ]
        return GraphRecord(
            example_id=f"{self.source_name.lower()}_{example_id}",
            target=target,
            evidence_nodes=evidence_nodes,
            candidate_support_edges=[
                CandidateSupportEdge(
                    source=node.node_id,
                    target=target.target_id,
                    edge_type=node.stance_label,
                )
                for node in evidence_nodes
            ],
            provenance_edges=[],
            labels={
                "gold_label": gold_label,
                "split": self.split,
                "source_dataset": self.source_name,
            },
            metadata={
                "source_dataset": self.source_name,
                "source_path": self.path,
                "real_data": True,
                "raw_id": example_id,
                "raw_fields": sorted(raw_row.keys()),
            },
        )


class AVeriTeCAdapter(_LocalRealDataAdapter):
    source_name = "AVeriTeC"

    def _row_to_graph(self, row: dict[str, Any], row_index: int) -> GraphRecord:
        example_id = str(
            row.get("claim_id")
            or row.get("id")
            or row.get("example_id")
            or row_index
        )
        claim = _first_text(row, "claim", "statement", "target")
        gold_label = _normalise_verdict(
            _first_text(row, "label", "verdict", "gold_label")
        )
        stance_label = _stance_for_state(gold_label)
        evidence_nodes = []
        for evidence_index, evidence in enumerate(_averitec_evidence_items(row)):
            text = _qa_text(evidence)
            if not text:
                continue
            evidence_nodes.append(
                EvidenceNode(
                    node_id=f"averitec_{example_id}_e{evidence_index}",
                    node_type="QAAnswer",
                    content=text,
                    source_id=str(evidence.get("source_url") or evidence.get("url") or "AVeriTeC"),
                    document_id=str(
                        evidence.get("source_url")
                        or evidence.get("url")
                        or evidence.get("source")
                        or f"{example_id}_{evidence_index}"
                    ),
                    chunk_id=str(evidence_index),
                    stance_label=stance_label,
                    generation_tag="real_averitec_qa",
                    metadata={"source_dataset": self.source_name},
                )
            )
        if not evidence_nodes and row.get("justification"):
            evidence_nodes.append(
                EvidenceNode(
                    node_id=f"averitec_{example_id}_justification",
                    node_type="QAAnswer",
                    content=str(row["justification"]),
                    source_id="AVeriTeC",
                    document_id=f"{example_id}_justification",
                    chunk_id="0",
                    stance_label=stance_label,
                    generation_tag="real_averitec_justification",
                    metadata={"source_dataset": self.source_name},
                )
            )
        return self._graph(
            example_id=example_id,
            claim=claim,
            gold_label=gold_label,
            evidence_nodes=evidence_nodes,
            raw_row=row,
        )


class FEVERAdapter(_LocalRealDataAdapter):
    source_name = "FEVER"

    def _row_to_graph(self, row: dict[str, Any], row_index: int) -> GraphRecord:
        example_id = str(row.get("id") or row.get("claim_id") or row_index)
        claim = _first_text(row, "claim", "statement", "target")
        gold_label = _normalise_verdict(
            _first_text(row, "label", "verdict", "gold_label")
        )
        stance_label = _stance_for_state(gold_label)
        evidence_nodes = []
        for evidence_index, evidence in enumerate(_fever_evidence_items(row)):
            text = _first_text(
                evidence,
                "text",
                "evidence_text",
                "sentence",
                "evidence_sentence",
            )
            if not text:
                continue
            page = str(
                evidence.get("page")
                or evidence.get("evidence_wiki_url")
                or row.get("evidence_wiki_url")
                or "FEVER"
            )
            sentence_id = str(
                evidence.get("sentence_id")
                or evidence.get("evidence_sentence_id")
                or row.get("evidence_sentence_id")
                or evidence_index
            )
            evidence_nodes.append(
                EvidenceNode(
                    node_id=f"fever_{example_id}_e{evidence_index}",
                    node_type="RetrievedEvidence",
                    content=text,
                    source_id="FEVER",
                    document_id=page,
                    chunk_id=sentence_id,
                    stance_label=stance_label,
                    generation_tag="real_fever_evidence",
                    metadata={"source_dataset": self.source_name},
                )
            )
        return self._graph(
            example_id=example_id,
            claim=claim,
            gold_label=gold_label,
            evidence_nodes=evidence_nodes,
            raw_row=row,
        )


class RAGTruthAdapter(_LocalRealDataAdapter):
    source_name = "RAGTruth"

    def _row_to_graph(self, row: dict[str, Any], row_index: int) -> GraphRecord:
        example_id = str(row.get("id") or row.get("response_id") or row_index)
        response = _first_text(
            row, "response", "generated_answer", "answer", "output", "claim"
        )
        hallucination = _ragtruth_hallucination(row)
        gold_label = "refute" if hallucination else "support"
        stance_label = _stance_for_state(gold_label)
        evidence_nodes = []
        for evidence_index, text in enumerate(_ragtruth_sources(row)):
            evidence_nodes.append(
                EvidenceNode(
                    node_id=f"ragtruth_{example_id}_e{evidence_index}",
                    node_type="RetrievedEvidence",
                    content=text,
                    source_id="RAGTruth",
                    document_id=str(row.get("source_id") or f"{example_id}_{evidence_index}"),
                    chunk_id=str(evidence_index),
                    stance_label=stance_label,
                    generation_tag="real_ragtruth_grounding",
                    metadata={"source_dataset": self.source_name},
                )
            )
        return self._graph(
            example_id=example_id,
            claim=response,
            gold_label=gold_label,
            evidence_nodes=evidence_nodes,
            raw_row=row,
        )


def _read_records(path: Path) -> List[dict[str, Any]]:
    if not path.exists():
        raise RealDataMissingError(f"Real dataset file not found: {path}")
    if path.suffix.lower() == ".jsonl":
        rows = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    value = json.loads(line)
                    if not isinstance(value, dict):
                        raise RealDataFormatError(f"JSONL rows must be objects: {path}")
                    rows.append(value)
        return rows
    if path.suffix.lower() == ".json":
        value = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(value, list):
            return [_ensure_dict(row, path) for row in value]
        if isinstance(value, dict):
            for key in ("data", "examples", "records", "claims"):
                if isinstance(value.get(key), list):
                    return [_ensure_dict(row, path) for row in value[key]]
            return [value]
        raise RealDataFormatError(f"JSON root must be an object or list: {path}")
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8", newline="") as handle:
            return [dict(row) for row in csv.DictReader(handle)]
    if path.suffix.lower() == ".parquet":
        try:
            import pandas as pd
        except ImportError as exc:
            raise RealDataFormatError(
                "Reading Parquet real-data files requires pandas and pyarrow"
            ) from exc
        frame = pd.read_parquet(path)
        return [_pythonise_record(row) for row in frame.to_dict(orient="records")]
    raise RealDataFormatError(f"Unsupported real dataset format: {path.suffix}")


def _ensure_dict(value: Any, path: Path) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise RealDataFormatError(f"Dataset rows must be objects: {path}")
    return value


def _pythonise_record(row: dict[str, Any]) -> dict[str, Any]:
    return {key: _pythonise_value(value) for key, value in row.items()}


def _pythonise_value(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return _pythonise_value(value.tolist())
    if isinstance(value, dict):
        return {key: _pythonise_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_pythonise_value(item) for item in value]
    if isinstance(value, tuple):
        return [_pythonise_value(item) for item in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, TypeError):
            return value
    return value


def _first_text(row: dict[str, Any], *keys: str) -> str:
    for key in keys:
        value = row.get(key)
        if value is None:
            continue
        if isinstance(value, str) and value.strip():
            return value.strip()
        if not isinstance(value, (dict, list, tuple)):
            text = str(value).strip()
            if text:
                return text
    raise RealDataFormatError(f"missing required text field among {keys}")


def _normalise_verdict(label: str) -> str:
    key = " ".join(
        str(label)
        .strip()
        .lower()
        .replace("_", " ")
        .replace("-", " ")
        .replace("/", " ")
        .split()
    )
    mapping = {
        "supports": "support",
        "supported": "support",
        "support": "support",
        "true": "support",
        "refutes": "refute",
        "refuted": "refute",
        "refute": "refute",
        "false": "refute",
        "not enough info": "insufficient",
        "not enough evidence": "insufficient",
        "nei": "insufficient",
        "insufficient": "insufficient",
        "conflicting evidence": "conflict",
        "conflicting evidence cherrypicking": "conflict",
        "conflicting": "conflict",
        "conflict": "conflict",
        "cherrypicking": "conflict",
        "cherry picking": "conflict",
    }
    if key not in mapping:
        raise RealDataFormatError(f"unknown real-data label: {label}")
    return mapping[key]


def _stance_for_state(state: str) -> str:
    return {
        "support": "supports",
        "refute": "refutes",
        "insufficient": "insufficient_for",
        "conflict": "conflicting",
    }[state]


def _fever_evidence_items(row: dict[str, Any]) -> List[dict[str, Any]]:
    evidence = row.get("evidence")
    if isinstance(evidence, list):
        items = []
        for item in evidence:
            if isinstance(item, dict):
                items.append(item)
            elif isinstance(item, str):
                items.append({"text": item})
        if items:
            return items
    if isinstance(evidence, str) and evidence.strip():
        return [{"text": evidence}]
    if row.get("evidence_text") or row.get("evidence_sentence"):
        return [row]
    return []


def _averitec_evidence_items(row: dict[str, Any]) -> List[dict[str, Any]]:
    items: List[dict[str, Any]] = []
    for key in ("questions", "question_answering_evidence", "qa_evidence", "evidence"):
        value = row.get(key)
        if isinstance(value, list):
            for entry in value:
                if isinstance(entry, dict):
                    question = str(entry.get("question") or entry.get("q") or "").strip()
                    answers = entry.get("answers") or entry.get("answer") or entry.get("responses")
                    for answer in _iter_answers(answers):
                        merged = dict(answer)
                        if question and not merged.get("question"):
                            merged["question"] = question
                        items.append(merged)
                elif isinstance(entry, str):
                    items.append({"answer": entry})
    if row.get("question") and row.get("answer"):
        items.append({"question": row["question"], "answer": row["answer"]})
    return items


def _iter_answers(value: Any) -> Iterable[dict[str, Any]]:
    if isinstance(value, list):
        for item in value:
            if isinstance(item, dict):
                yield item
            elif isinstance(item, str):
                yield {"answer": item}
    elif isinstance(value, dict):
        yield value
    elif isinstance(value, str) and value.strip():
        yield {"answer": value}


def _qa_text(evidence: dict[str, Any]) -> str:
    question = str(evidence.get("question") or "").strip()
    answer = str(
        evidence.get("answer")
        or evidence.get("text")
        or evidence.get("response")
        or ""
    ).strip()
    if question and answer:
        return f"Question: {question}\nAnswer: {answer}"
    return answer or question


def _ragtruth_sources(row: dict[str, Any]) -> List[str]:
    values = []
    for key in ("documents", "sources", "retrieved_contexts", "references", "context"):
        value = row.get(key)
        if isinstance(value, list):
            values.extend(_stringify_source(item) for item in value)
        elif isinstance(value, str) and value.strip():
            values.append(value.strip())
    if row.get("source"):
        values.append(_stringify_source(row["source"]))
    return [value for value in values if value]


def _stringify_source(value: Any) -> str:
    if isinstance(value, dict):
        for key in ("text", "content", "document", "passage"):
            if value.get(key):
                return str(value[key]).strip()
        return json.dumps(value, sort_keys=True)
    return str(value).strip()


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "hallucinated"}
    return False


def _ragtruth_hallucination(row: dict[str, Any]) -> bool:
    for key in ("hallucination", "is_hallucinated", "hallucinated"):
        if key in row:
            return _as_bool(row[key])
    processed = row.get("hallucination_labels_processed")
    if isinstance(processed, dict):
        return any(float(value or 0) > 0.0 for value in processed.values())
    labels = row.get("hallucination_labels")
    if isinstance(labels, list):
        return len(labels) > 0
    if isinstance(labels, str):
        stripped = labels.strip()
        return stripped not in {"", "[]", "null", "None"}
    return False
