import json
import zipfile

from agentic_ev.adapters import FEVERAdapter
from agentic_ev.fever_prepare import build_fever_sentence_index, prepare_fever_records


def _write_jsonl(path, rows):
    path.write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n",
        encoding="utf-8",
    )


def test_prepare_fever_records_joins_wiki_sentence_text(tmp_path):
    claims_path = tmp_path / "shared_task_dev.jsonl"
    wiki_path = tmp_path / "wiki-pages"
    wiki_path.mkdir()
    output_path = tmp_path / "fever_prepared.jsonl"

    _write_jsonl(
        claims_path,
        [
            {
                "id": 101,
                "claim": "The Nile is a river in Africa.",
                "label": "SUPPORTS",
                "evidence": [[[1, 2, "Nile", 0]]],
            },
            {
                "id": 102,
                "claim": "The Moon is made of cheese.",
                "label": "REFUTES",
                "evidence": [[[3, 4, "Moon", 1]]],
            },
        ],
    )
    _write_jsonl(
        wiki_path / "wiki-001.jsonl",
        [
            {
                "id": "Nile",
                "lines": "0\tThe Nile is a major river in northeastern Africa.\n1\tIt flows north.\n",
            },
            {
                "id": "Moon",
                "lines": "0\tThe Moon orbits Earth.\n1\tThe Moon is composed of rock and metal.\n",
            },
        ],
    )

    summary = prepare_fever_records(
        claims_path=claims_path,
        wiki_pages_path=wiki_path,
        output_path=output_path,
        split="train",
    )

    assert summary["claims_read"] == 2
    assert summary["records_written"] == 2
    assert summary["records_without_evidence"] == 0

    graphs = FEVERAdapter(path=str(output_path), split="train").load_base_graphs()
    assert [graph.target.gold_label for graph in graphs] == ["support", "refute"]
    assert graphs[0].evidence_nodes[0].content == "The Nile is a major river in northeastern Africa."
    assert graphs[1].evidence_nodes[0].content == "The Moon is composed of rock and metal."
    assert graphs[0].metadata["source_dataset"] == "FEVER"


def test_prepare_fever_records_can_keep_nei_with_missing_placeholder(tmp_path):
    claims_path = tmp_path / "train.jsonl"
    wiki_path = tmp_path / "wiki-pages"
    wiki_path.mkdir()
    output_path = tmp_path / "fever_prepared.jsonl"

    _write_jsonl(
        claims_path,
        [
            {
                "id": 201,
                "claim": "A claim without enough evidence.",
                "label": "NOT ENOUGH INFO",
                "evidence": [],
            }
        ],
    )
    _write_jsonl(wiki_path / "wiki-001.jsonl", [])

    summary = prepare_fever_records(
        claims_path=claims_path,
        wiki_pages_path=wiki_path,
        output_path=output_path,
        split="dev",
        keep_nei=True,
    )

    assert summary["records_written"] == 1
    assert summary["records_without_evidence"] == 1

    [graph] = FEVERAdapter(path=str(output_path), split="dev").load_base_graphs()
    assert graph.target.gold_label == "insufficient"
    assert graph.evidence_nodes[0].node_type == "MissingEvidencePlaceholder"


def test_sentence_index_can_filter_to_requested_refs(tmp_path):
    wiki_path = tmp_path / "wiki-pages"
    wiki_path.mkdir()
    _write_jsonl(
        wiki_path / "wiki-001.jsonl",
        [
            {
                "id": "Needed_Page",
                "lines": "0\tNeeded sentence.\n1\tUnused sentence from needed page.\n",
            },
            {
                "id": "Unused_Page",
                "lines": "0\tThis page should not be indexed.\n",
            },
        ],
    )

    index = build_fever_sentence_index(wiki_path, requested_refs={("Needed_Page", 0)})

    assert index == {("Needed_Page", 0): "Needed sentence."}


def test_sentence_index_skips_macos_resource_fork_members_in_zip(tmp_path):
    zip_path = tmp_path / "wiki-pages.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr(
            "wiki-pages/wiki-001.jsonl",
            json.dumps(
                {
                    "id": "Zip_Page",
                    "lines": "0\tSentence from real member.\n",
                }
            )
            + "\n",
        )
        archive.writestr("__MACOSX/wiki-pages/._wiki-001.jsonl", b"\x00\x05binary")

    index = build_fever_sentence_index(zip_path, requested_refs={("Zip_Page", 0)})

    assert index == {("Zip_Page", 0): "Sentence from real member."}
