from __future__ import annotations

import argparse
import json
import posixpath
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Set, Tuple


def prepare_fever_records(
    *,
    claims_path: str | Path,
    wiki_pages_path: str | Path,
    output_path: str | Path,
    split: str,
    limit: int | None = None,
    keep_nei: bool = False,
) -> dict:
    claim_rows = list(_read_jsonl(Path(claims_path)))
    requested_refs = _requested_refs(claim_rows, limit=limit, keep_nei=keep_nei)
    sentence_index = build_fever_sentence_index(
        wiki_pages_path, requested_refs=requested_refs
    )
    claims_read = 0
    records_written = 0
    records_without_evidence = 0

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for claim_row in claim_rows:
            claims_read += 1
            if limit is not None and records_written >= limit:
                break
            label = str(claim_row.get("label", ""))
            evidence = _claim_evidence(claim_row, sentence_index)
            if not evidence and label.upper() != "NOT ENOUGH INFO" and not keep_nei:
                continue
            if not evidence and label.upper() == "NOT ENOUGH INFO" and not keep_nei:
                continue
            if not evidence:
                records_without_evidence += 1
            prepared = {
                "id": claim_row.get("id", records_written),
                "claim": claim_row["claim"],
                "label": label,
                "evidence": evidence,
                "split": split,
                "source_dataset": "FEVER",
            }
            handle.write(json.dumps(prepared, sort_keys=True) + "\n")
            records_written += 1

    return {
        "claims_read": claims_read,
        "records_written": records_written,
        "records_without_evidence": records_without_evidence,
        "wiki_sentences_indexed": len(sentence_index),
        "output_path": str(output),
    }


def build_fever_sentence_index(
    wiki_pages_path: str | Path,
    requested_refs: Set[Tuple[str, int]] | None = None,
) -> Dict[Tuple[str, int], str]:
    index: Dict[Tuple[str, int], str] = {}
    for page in _iter_wiki_pages(Path(wiki_pages_path)):
        page_id = str(page.get("id", ""))
        if not page_id:
            continue
        for sentence_id, sentence in _parse_fever_lines(str(page.get("lines", ""))):
            if requested_refs is not None and (page_id, sentence_id) not in requested_refs:
                continue
            index[(page_id, sentence_id)] = sentence
        if requested_refs is not None and len(index) >= len(requested_refs):
            break
    return index


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare FEVER annotations by joining evidence references to wiki sentence text."
    )
    parser.add_argument("--claims", required=True, help="FEVER annotation JSONL")
    parser.add_argument(
        "--wiki-pages",
        required=True,
        help="FEVER wiki pages directory, JSONL file, or wiki-pages.zip",
    )
    parser.add_argument("--output", required=True, help="Prepared FEVER JSONL output")
    parser.add_argument("--split", default="train", help="Split label to store")
    parser.add_argument("--limit", type=int, default=None, help="Max records to write")
    parser.add_argument(
        "--keep-nei",
        action="store_true",
        help="Keep NOT ENOUGH INFO rows with missing evidence placeholders",
    )
    args = parser.parse_args()

    summary = prepare_fever_records(
        claims_path=args.claims,
        wiki_pages_path=args.wiki_pages,
        output_path=args.output,
        split=args.split,
        limit=args.limit,
        keep_nei=args.keep_nei,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


def _claim_evidence(
    claim_row: dict[str, Any], sentence_index: Dict[Tuple[str, int], str]
) -> List[dict[str, Any]]:
    seen = set()
    evidence_items = []
    for page_id, sentence_id in _iter_evidence_refs(claim_row):
        key = (page_id, sentence_id)
        if key in seen:
            continue
        seen.add(key)
        text = sentence_index.get(key)
        if not text:
            continue
        evidence_items.append(
            {
                "text": text,
                "page": page_id,
                "sentence_id": sentence_id,
            }
        )
    return evidence_items


def _requested_refs(
    claim_rows: List[dict[str, Any]], *, limit: int | None, keep_nei: bool
) -> Set[Tuple[str, int]]:
    refs: Set[Tuple[str, int]] = set()
    candidate_count = 0
    for claim_row in claim_rows:
        label = str(claim_row.get("label", ""))
        row_refs = set(_iter_evidence_refs(claim_row))
        if row_refs:
            refs.update(row_refs)
            candidate_count += 1
        elif keep_nei and label.upper() == "NOT ENOUGH INFO":
            candidate_count += 1
        if limit is not None and candidate_count >= limit:
            break
    return refs


def _iter_evidence_refs(claim_row: dict[str, Any]) -> Iterator[Tuple[str, int]]:
    evidence = claim_row.get("evidence", [])
    if not isinstance(evidence, list):
        return
    for group in evidence:
        if not isinstance(group, list):
            continue
        for item in group:
            if not isinstance(item, list) or len(item) < 4:
                continue
            page_id = item[2]
            sentence_id = item[3]
            if page_id in (None, "") or sentence_id in (None, ""):
                continue
            try:
                yield str(page_id), int(sentence_id)
            except (TypeError, ValueError):
                continue


def _iter_wiki_pages(path: Path) -> Iterator[dict[str, Any]]:
    if path.is_dir():
        for jsonl_path in sorted(path.rglob("*.jsonl")):
            yield from _read_jsonl(jsonl_path)
        return
    if path.suffix.lower() == ".jsonl":
        yield from _read_jsonl(path)
        return
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            for name in sorted(archive.namelist()):
                if not _is_real_jsonl_zip_member(name):
                    continue
                with archive.open(name) as member:
                    for raw_line in member:
                        line = raw_line.decode("utf-8").strip()
                        if line:
                            yield json.loads(line)
        return
    raise ValueError(f"unsupported FEVER wiki pages path: {path}")


def _is_real_jsonl_zip_member(name: str) -> bool:
    parts = name.split("/")
    basename = posixpath.basename(name)
    return (
        name.endswith(".jsonl")
        and "__MACOSX" not in parts
        and not basename.startswith("._")
    )


def _read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _parse_fever_lines(lines: str) -> Iterator[Tuple[int, str]]:
    for raw_line in lines.splitlines():
        parts = raw_line.split("\t")
        if len(parts) < 2:
            continue
        try:
            sentence_id = int(parts[0])
        except ValueError:
            continue
        sentence = parts[1].strip()
        if sentence:
            yield sentence_id, sentence


if __name__ == "__main__":
    main()
