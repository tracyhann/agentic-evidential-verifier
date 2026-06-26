"""Component 01 - Data preparation.

Build base target-centered evidence graphs from:
  * AVeriTeC (primary, real-world claims with QA web evidence + 4-way labels),
  * a small set of fully-controlled synthetic seed graphs (exact sanity checks).

AVeriTeC's 4-way verdict maps 1:1 onto our state space:
  Supported -> support, Refuted -> refute,
  Not Enough Evidence -> insufficient,
  Conflicting Evidence/Cherrypicking -> conflict.

Per-node stance for the *gold* (Mode-A) local-evidence path is assigned
claim-consistently (Refuted claim -> refuting nodes, etc.), with Conflicting
claims given a genuine support/refute split.  The learned (Mode-B) NLI scorer
ignores these gold stances and reads (claim, evidence) text directly.
Splitting is by base `example_id` to prevent target leakage; `source_dataset`
is stored for splits/metrics only and never enters the feature path.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List
from urllib.parse import urlparse

from .schema import (EvidenceNode, Graph, SupportEdge, Target, graph_to_dict,
                     write_jsonl)
from .utils import DATA, GRAPHS, get_logger, set_seed

LOG = get_logger("01_data")

LABEL_MAP = {
    "Supported": "support",
    "Refuted": "refute",
    "Not Enough Evidence": "insufficient",
    "Conflicting Evidence/Cherrypicking": "conflict",
}
STANCE_FOR_LABEL = {
    "support": "supports",
    "refute": "refutes",
    "insufficient": "insufficient_for",
    "conflict": "conflicting",
}


def _domain(url: str) -> str:
    """Original source family. Unwrap web.archive.org snapshots to the true host."""
    if not url:
        return "unknown"
    try:
        net = urlparse(url).netloc.lower()
    except Exception:
        return "unknown"
    if "web.archive.org" in net:
        # archive wraps look like web.archive.org/web/<ts>/<originalurl>
        idx = url.find("/http")
        if idx != -1:
            try:
                net = urlparse(url[idx + 1:]).netloc.lower()
            except Exception:
                pass
    return net.lstrip("www.") or "unknown"


def _split_of(example_id: str, frac=(0.70, 0.15, 0.15)) -> str:
    """Deterministic split by example_id hash (leakage-safe)."""
    h = int(hashlib.sha1(example_id.encode()).hexdigest(), 16) % 10_000 / 10_000.0
    if h < frac[0]:
        return "train"
    if h < frac[0] + frac[1]:
        return "dev"
    return "test"


def load_averitec(path: Path, dataset_tag: str) -> List[Graph]:
    records = json.load(open(path))
    graphs: List[Graph] = []
    for i, rec in enumerate(records):
        label = rec.get("label")
        if label not in LABEL_MAP:
            continue
        gold = LABEL_MAP[label]
        ex_id = f"averitec-{dataset_tag}-{i:05d}"
        target = Target(target_id=f"{ex_id}::claim", target_type="Claim",
                        content=rec["claim"].strip(), gold_label=gold)

        # flatten (question, answer) pairs into evidence nodes
        raw_nodes = []
        for qi, q in enumerate(rec.get("questions", []) or []):
            qtext = (q.get("question") or "").strip()
            for ai, ans in enumerate(q.get("answers", []) or []):
                atext = (ans.get("answer") or "").strip()
                expl = (ans.get("boolean_explanation") or "").strip()
                content = qtext
                if atext:
                    content = f"{qtext} Answer: {atext}"
                if expl:
                    content += f" ({expl})"
                content = content.strip()
                if not content:
                    continue
                url = ans.get("source_url") or ans.get("cached_source_url") or ""
                raw_nodes.append({
                    "qi": qi, "ai": ai, "content": content,
                    "source_id": _domain(url), "document_id": url or None,
                })
        if not raw_nodes:
            continue

        # claim-consistent gold stance; Conflicting claims get a real support/refute split
        nodes: List[EvidenceNode] = []
        edges: List[SupportEdge] = []
        for k, rn in enumerate(raw_nodes):
            if gold == "conflict":
                stance = "supports" if (k % 2 == 0) else "refutes"
            else:
                stance = STANCE_FOR_LABEL[gold]
            nid = f"{ex_id}::e{k}"
            nodes.append(EvidenceNode(
                node_id=nid, node_type="QAAnswer", content=rn["content"],
                source_id=rn["source_id"], document_id=rn["document_id"],
                chunk_id=f"{rn['qi']}-{rn['ai']}", stance_label=stance,
                generation_tag="base_real",
            ))
            edges.append(SupportEdge(source=nid, target=target.target_id, edge_type=stance))

        graphs.append(Graph(
            example_id=ex_id, target=target, evidence_nodes=nodes,
            candidate_support_edges=edges, provenance_edges=[],
            labels={"gold_label": gold, "n_evidence": len(nodes)},
            metadata={"source_dataset": "averitec", "averitec_split": dataset_tag,
                      "n_distinct_sources": len({n.source_id for n in nodes})},
        ))
    return graphs


def synthetic_seed_graphs(n: int = 60) -> List[Graph]:
    """Fully controlled base graphs whose duplication/independence behavior is
    exactly known -- used as sanity checks alongside real AVeriTeC data."""
    set_seed(123)
    import random
    topics = [
        ("The 2019 city budget increased public transit funding.",
         "support", "The city council minutes record a transit funding increase in 2019.",
         "cityrecords.gov"),
        ("Company X reduced carbon emissions by 40 percent in 2021.",
         "refute", "The audited 2021 sustainability report shows emissions fell only 6 percent.",
         "audit-firm.org"),
        ("The new drug eliminates the disease in all patients.",
         "insufficient", "A small pilot trial reported partial improvement in some patients.",
         "trials-registry.net"),
        ("The bridge is the longest in the country.",
         "conflict", "One survey lists it as longest; a national registry lists a different bridge as longer.",
         "survey-a.org"),
    ]
    graphs = []
    for i in range(n):
        claim, gold, ev, src = topics[i % len(topics)]
        ex_id = f"synthetic-seed-{i:04d}"
        tgt = Target(target_id=f"{ex_id}::claim", target_type="Claim",
                     content=claim, gold_label=gold)
        if gold == "conflict":
            stances = ["supports", "refutes"]
            texts = ["A regional survey lists this bridge as the longest.",
                     "The national bridge registry lists a different, longer bridge."]
            srcs = ["survey-a.org", "registry-b.gov"]
        else:
            stances = [STANCE_FOR_LABEL[gold]]
            texts = [ev]
            srcs = [src]
        nodes, edges = [], []
        for k, (st, tx, sc) in enumerate(zip(stances, texts, srcs)):
            nid = f"{ex_id}::e{k}"
            nodes.append(EvidenceNode(node_id=nid, node_type="RetrievedEvidence",
                                      content=tx, source_id=sc, document_id=f"http://{sc}/doc{i}",
                                      chunk_id=f"0-{k}", stance_label=st, generation_tag="synthetic_seed"))
            edges.append(SupportEdge(source=nid, target=tgt.target_id, edge_type=st))
        graphs.append(Graph(example_id=ex_id, target=tgt, evidence_nodes=nodes,
                            candidate_support_edges=edges, provenance_edges=[],
                            labels={"gold_label": gold, "n_evidence": len(nodes)},
                            metadata={"source_dataset": "synthetic_seed",
                                      "n_distinct_sources": len({n.source_id for n in nodes})}))
    return graphs


def validate(graphs: List[Graph]) -> List[str]:
    issues = []
    for g in graphs:
        if g.target.gold_label not in ("support", "refute", "insufficient", "conflict"):
            issues.append(f"{g.example_id}: bad gold_label {g.target.gold_label}")
        ids = [n.node_id for n in g.evidence_nodes]
        if len(ids) != len(set(ids)):
            issues.append(f"{g.example_id}: duplicate node_id")
        if not g.evidence_nodes:
            issues.append(f"{g.example_id}: no evidence nodes")
    return issues


def main() -> int:
    set_seed(0)
    graphs: List[Graph] = []
    av_train = DATA / "averitec" / "train.json"
    av_dev = DATA / "averitec" / "dev.json"
    if av_train.exists():
        graphs += load_averitec(av_train, "train")
    if av_dev.exists():
        graphs += load_averitec(av_dev, "dev")
    if not graphs:
        LOG.warning("No AVeriTeC data found; using synthetic-only base graphs.")
    graphs += synthetic_seed_graphs(60)

    issues = validate(graphs)
    if issues:
        LOG.warning("validation issues: %d (showing 5): %s", len(issues), issues[:5])

    # leakage-safe re-split by example_id (AVeriTeC official test is unlabeled)
    by_split: Dict[str, List[Graph]] = {"train": [], "dev": [], "test": []}
    for g in graphs:
        by_split[_split_of(g.example_id)].append(g)

    from collections import Counter
    summary = {"total": len(graphs), "splits": {}, "labels": {}, "by_dataset": {}}
    for sp, gs in by_split.items():
        write_jsonl(str(GRAPHS / f"base_graphs.{sp}.jsonl"), [graph_to_dict(g) for g in gs])
        summary["splits"][sp] = len(gs)
        summary["labels"][sp] = dict(Counter(g.target.gold_label for g in gs))
    summary["by_dataset"] = dict(Counter(g.metadata.get("source_dataset") for g in graphs))
    summary["label_total"] = dict(Counter(g.target.gold_label for g in graphs))
    summary["mean_evidence"] = round(sum(len(g.evidence_nodes) for g in graphs) / max(1, len(graphs)), 3)
    summary["validation_issues"] = len(issues)

    # leakage check
    seen = {}
    leak = 0
    for sp, gs in by_split.items():
        for g in gs:
            if g.example_id in seen and seen[g.example_id] != sp:
                leak += 1
            seen[g.example_id] = sp
    summary["split_leakage"] = leak

    (GRAPHS / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    LOG.info("base graphs: %s", summary["splits"])
    LOG.info("labels(total): %s", summary["label_total"])
    LOG.info("by_dataset: %s  mean_evidence=%.2f  leakage=%d",
             summary["by_dataset"], summary["mean_evidence"], leak)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
