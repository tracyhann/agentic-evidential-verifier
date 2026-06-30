import json

import pytest

from agentic_ev.adapters import (
    AVeriTeCAdapter,
    FEVERAdapter,
    RAGTruthAdapter,
    RealDataMissingError,
)
from agentic_ev.schema import validate_graph_record


def _write_jsonl(path, rows):
    path.write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n",
        encoding="utf-8",
    )


def test_fever_adapter_loads_prepared_real_records(tmp_path):
    path = tmp_path / "fever.jsonl"
    _write_jsonl(
        path,
        [
            {
                "id": 11,
                "claim": "The Nile is a river in Africa.",
                "label": "SUPPORTS",
                "evidence": [
                    {
                        "text": "The Nile is a major north-flowing river in northeastern Africa.",
                        "page": "Nile",
                        "sentence_id": 0,
                    }
                ],
            },
            {
                "id": 12,
                "claim": "The Moon is made of cheese.",
                "label": "REFUTES",
                "evidence_text": "The Moon is composed of rock and metal.",
                "evidence_wiki_url": "Moon",
                "evidence_sentence_id": 3,
            },
        ],
    )

    graphs = FEVERAdapter(path=str(path), split="train").load_base_graphs()

    assert [graph.target.gold_label for graph in graphs] == ["support", "refute"]
    assert graphs[0].metadata["source_dataset"] == "FEVER"
    assert graphs[0].labels["split"] == "train"
    assert graphs[0].evidence_nodes[0].stance_label == "supports"
    assert graphs[1].evidence_nodes[0].stance_label == "refutes"
    assert all(validate_graph_record(graph) == [] for graph in graphs)


def test_averitec_adapter_loads_qa_evidence(tmp_path):
    path = tmp_path / "averitec.json"
    path.write_text(
        json.dumps(
            [
                {
                    "claim_id": "av-1",
                    "claim": "A city introduced a new clean-air rule.",
                    "label": "Supported",
                    "questions": [
                        {
                            "question": "What rule was introduced?",
                            "answers": [
                                {
                                    "answer": "The city introduced a clean-air rule in 2024.",
                                    "source_url": "https://example.org/rule",
                                }
                            ],
                        }
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )

    [graph] = AVeriTeCAdapter(path=str(path), split="dev").load_base_graphs()

    assert graph.target.gold_label == "support"
    assert graph.metadata["source_dataset"] == "AVeriTeC"
    assert graph.evidence_nodes[0].node_type == "QAAnswer"
    assert "What rule was introduced?" in graph.evidence_nodes[0].content
    assert validate_graph_record(graph) == []


def test_real_adapter_skips_malformed_rows_when_other_rows_are_valid(tmp_path):
    path = tmp_path / "averitec_with_bad_row.json"
    path.write_text(
        json.dumps(
            [
                {
                    "claim_id": "bad-empty-claim",
                    "claim": "",
                    "label": "Supported",
                    "questions": [
                        {
                            "question": "Is there evidence?",
                            "answers": [{"answer": "Yes, but the claim is empty."}],
                        }
                    ],
                },
                {
                    "claim_id": "valid-row",
                    "claim": "A valid row should still load.",
                    "label": "Supported",
                    "questions": [
                        {
                            "question": "What should load?",
                            "answers": [{"answer": "The valid row should load."}],
                        }
                    ],
                },
            ]
        ),
        encoding="utf-8",
    )

    graphs = AVeriTeCAdapter(path=str(path), split="train").load_base_graphs()

    assert [graph.example_id for graph in graphs] == ["averitec_valid-row"]
    assert graphs[0].target.content == "A valid row should still load."
    assert validate_graph_record(graphs[0]) == []


def test_ragtruth_adapter_loads_grounding_records(tmp_path):
    path = tmp_path / "ragtruth.jsonl"
    _write_jsonl(
        path,
        [
            {
                "id": "rt-1",
                "response": "The policy started in 2024.",
                "source": "The policy started in 2021.",
                "hallucination": True,
            },
            {
                "id": "rt-2",
                "response": "The capital of France is Paris.",
                "documents": ["France's capital city is Paris."],
                "hallucination": False,
            },
        ],
    )

    graphs = RAGTruthAdapter(path=str(path), split="test").load_base_graphs()

    assert [graph.target.gold_label for graph in graphs] == ["refute", "support"]
    assert graphs[0].evidence_nodes[0].stance_label == "refutes"
    assert graphs[1].evidence_nodes[0].stance_label == "supports"
    assert all(validate_graph_record(graph) == [] for graph in graphs)


def test_ragtruth_adapter_loads_processed_parquet_schema(tmp_path):
    pd = pytest.importorskip("pandas")

    path = tmp_path / "ragtruth.parquet"
    pd.DataFrame(
        [
            {
                "id": "rt-pq-1",
                "query": "Summarize the passage.",
                "context": "The source passage says the event happened in 2020.",
                "output": "The event happened in 2021.",
                "hallucination_labels_processed": {
                    "evident_conflict": 1,
                    "baseless_info": 0,
                },
            }
        ]
    ).to_parquet(path)

    [graph] = RAGTruthAdapter(path=str(path), split="train").load_base_graphs()

    assert graph.example_id == "ragtruth_rt-pq-1"
    assert graph.target.gold_label == "refute"
    assert graph.target.content == "The event happened in 2021."
    assert graph.evidence_nodes[0].content == "The source passage says the event happened in 2020."


def test_real_adapter_missing_file_is_explicit(tmp_path):
    with pytest.raises(RealDataMissingError, match="Real dataset file not found"):
        FEVERAdapter(path=str(tmp_path / "missing.jsonl")).load_base_graphs()


def test_averitec_adapter_reads_parquet_when_available(tmp_path):
    pd = pytest.importorskip("pandas")

    path = tmp_path / "averitec.parquet"
    pd.DataFrame(
        [
            {
                "claim_id": "av-pq-1",
                "claim": "A real dataset row can arrive as parquet.",
                "label": "Supported",
                "questions": [
                    {
                        "question": "What format is supported?",
                        "answers": [{"answer": "Parquet is supported."}],
                    }
                ],
            }
        ]
    ).to_parquet(path)

    [graph] = AVeriTeCAdapter(path=str(path), split="train").load_base_graphs()

    assert graph.example_id == "averitec_av-pq-1"
    assert graph.target.gold_label == "support"
    assert graph.evidence_nodes[0].node_type == "QAAnswer"
