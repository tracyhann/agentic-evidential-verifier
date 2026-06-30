from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from typing import Dict, List

from agentic_ev.schema import EvidenceNode, GraphRecord

FORBIDDEN_FEATURES = {"source_dataset", "split", "perturbation_family", "generation_tag"}


@dataclass(frozen=True)
class ProjectorConfig:
    text_dim: int = 64
    meta_dim: int = 32
    node_dim: int = 256
    pair_dim: int = 256
    encoder_version: str = "hashing-text-v1"


DEFAULT_PROJECTOR_CONFIG = ProjectorConfig()


@dataclass(frozen=True)
class EncodedText:
    values: List[float]
    cache_key: str
    dim: int
    encoder_version: str


@dataclass(frozen=True)
class ProjectedNode:
    node_id: str
    h_target: List[float]
    h_evidence: List[float]
    z_meta: List[float]
    z_node: List[float]
    metadata_features: Dict[str, object]


@dataclass(frozen=True)
class ProjectedEvidencePair:
    left_node_id: str
    right_node_id: str
    h_left: List[float]
    h_right: List[float]
    z_pair: List[float]
    metadata_features: Dict[str, object]


class HashingTextEncoder:
    def __init__(self, dim: int = 64, version: str = "hashing-text-v1") -> None:
        self.dim = dim
        self.version = version

    def encode(self, text: str) -> EncodedText:
        vector = [0.0] * self.dim
        tokens = _tokenize(text)
        for token in tokens:
            digest = hashlib.sha256(f"{self.version}:{token}".encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        normalized = _l2_normalize(vector)
        cache_key = hashlib.sha256(
            f"{self.version}|{self.dim}|{_normalize_text(text)}".encode("utf-8")
        ).hexdigest()
        return EncodedText(
            values=normalized,
            cache_key=cache_key,
            dim=self.dim,
            encoder_version=self.version,
        )


def project_node(
    graph: GraphRecord,
    node: EvidenceNode,
    config: ProjectorConfig = DEFAULT_PROJECTOR_CONFIG,
) -> ProjectedNode:
    encoder = HashingTextEncoder(dim=config.text_dim, version=config.encoder_version)
    h_target = encoder.encode(graph.target.content).values
    h_evidence = encoder.encode(node.content).values
    metadata = safe_node_metadata(graph, node)
    z_meta = _hash_metadata(metadata, config.meta_dim, namespace="node-meta")
    text_pair = _text_pair_features(h_target, h_evidence)
    z_node = _compress_vector(text_pair + z_meta, config.node_dim, namespace="z-node")
    return ProjectedNode(
        node_id=node.node_id,
        h_target=h_target,
        h_evidence=h_evidence,
        z_meta=z_meta,
        z_node=z_node,
        metadata_features=metadata,
    )


def project_evidence_pair(
    graph: GraphRecord,
    left: EvidenceNode,
    right: EvidenceNode,
    config: ProjectorConfig = DEFAULT_PROJECTOR_CONFIG,
) -> ProjectedEvidencePair:
    encoder = HashingTextEncoder(dim=config.text_dim, version=config.encoder_version)
    h_left = encoder.encode(left.content).values
    h_right = encoder.encode(right.content).values
    metadata = safe_pair_metadata(graph, left, right)
    z_meta = _hash_metadata(metadata, config.meta_dim, namespace="pair-meta")
    pair_features = _text_pair_features(h_left, h_right) + z_meta
    z_pair = _compress_vector(pair_features, config.pair_dim, namespace="z-pair")
    return ProjectedEvidencePair(
        left_node_id=left.node_id,
        right_node_id=right.node_id,
        h_left=h_left,
        h_right=h_right,
        z_pair=z_pair,
        metadata_features=metadata,
    )


def safe_node_metadata(graph: GraphRecord, node: EvidenceNode) -> Dict[str, object]:
    return {
        "node_type": node.node_type,
        "source_id": node.source_id or "unknown",
        "document_id": node.document_id or "unknown",
        "chunk_id": node.chunk_id or "unknown",
        "has_parent_link": bool(node.metadata.get("parent_node_id")),
        "target_type": graph.target.target_type,
    }


def safe_pair_metadata(
    graph: GraphRecord, left: EvidenceNode, right: EvidenceNode
) -> Dict[str, object]:
    edge_type = _dependency_edge_type(graph, left.node_id, right.node_id)
    same_source = bool(left.source_id and right.source_id and left.source_id == right.source_id)
    same_document = bool(
        left.document_id and right.document_id and left.document_id == right.document_id
    )
    has_parent_link = (
        left.metadata.get("parent_node_id") == right.node_id
        or right.metadata.get("parent_node_id") == left.node_id
    )
    return {
        "left_node_type": left.node_type,
        "right_node_type": right.node_type,
        "same_source": same_source,
        "same_document": same_document,
        "has_parent_link": has_parent_link,
        "dependency_edge_type": edge_type or "none",
        "target_type": graph.target.target_type,
    }


def cosine_similarity(left: List[float], right: List[float]) -> float:
    if len(left) != len(right):
        raise ValueError("cosine inputs must have the same dimension")
    numerator = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return numerator / (left_norm * right_norm)


def projector_diagnostics_report(graphs: List[GraphRecord]) -> str:
    config = DEFAULT_PROJECTOR_CONFIG
    forbidden_seen = False
    shape_ok = True
    for graph in graphs[: min(50, len(graphs))]:
        for node in graph.evidence_nodes:
            projected = project_node(graph, node, config=config)
            if len(projected.h_target) != config.text_dim:
                shape_ok = False
            if len(projected.h_evidence) != config.text_dim:
                shape_ok = False
            if len(projected.z_meta) != config.meta_dim:
                shape_ok = False
            if len(projected.z_node) != config.node_dim:
                shape_ok = False
            forbidden_seen = forbidden_seen or bool(
                FORBIDDEN_FEATURES.intersection(projected.metadata_features.keys())
            )

    supportive_closer = _supportive_evidence_closer_diagnostic()
    lines = [
        "# Projector Diagnostics",
        "",
        f"Encoder version: {config.encoder_version}",
        f"Text dimension: {config.text_dim}",
        f"Metadata dimension: {config.meta_dim}",
        f"Node dimension: {config.node_dim}",
        f"Pair dimension: {config.pair_dim}",
        f"Shape consistency: {'yes' if shape_ok else 'no'}",
        f"Forbidden features excluded: {'no' if forbidden_seen else 'yes'}",
        f"Supportive evidence closer than random: {'yes' if supportive_closer else 'no'}",
        "",
        "This deterministic hashing projector is a first-experiment stand-in for a frozen encoder.",
        "It does not train projection layers or pull external model weights.",
        "",
    ]
    return "\n".join(lines)


def _dependency_edge_type(graph: GraphRecord, left_id: str, right_id: str) -> str | None:
    for edge in graph.provenance_edges:
        if {edge.source, edge.target} == {left_id, right_id}:
            return edge.edge_type
    return None


def _supportive_evidence_closer_diagnostic() -> bool:
    encoder = HashingTextEncoder(dim=DEFAULT_PROJECTOR_CONFIG.text_dim)
    target = encoder.encode("The policy reduced unemployment after the reform.").values
    supportive = encoder.encode(
        "The reform policy reduced unemployment according to the source."
    ).values
    unrelated = encoder.encode(
        "A restaurant inspection discussed kitchen equipment and opening hours."
    ).values
    return cosine_similarity(target, supportive) > cosine_similarity(target, unrelated)


def _text_pair_features(left: List[float], right: List[float]) -> List[float]:
    return (
        list(left)
        + list(right)
        + [a * b for a, b in zip(left, right)]
        + [abs(a - b) for a, b in zip(left, right)]
    )


def _hash_metadata(metadata: Dict[str, object], dim: int, namespace: str) -> List[float]:
    vector = [0.0] * dim
    for key, value in sorted(metadata.items()):
        if key in FORBIDDEN_FEATURES:
            continue
        token = f"{namespace}:{key}={value}"
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[index] += sign
    return _l2_normalize(vector)


def _compress_vector(values: List[float], dim: int, namespace: str) -> List[float]:
    compressed = [0.0] * dim
    for index, value in enumerate(values):
        digest = hashlib.sha256(f"{namespace}:{index}".encode("utf-8")).digest()
        out_index = int.from_bytes(digest[:4], "big") % dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        compressed[out_index] += sign * value
    return _l2_normalize(compressed)


def _l2_normalize(values: List[float]) -> List[float]:
    norm = math.sqrt(sum(value * value for value in values))
    if norm == 0.0:
        return values
    return [value / norm for value in values]


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _normalize_text(text: str) -> str:
    return " ".join(_tokenize(text))
