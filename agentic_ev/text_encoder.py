from __future__ import annotations

import hashlib
import math
import random
import re
from dataclasses import dataclass
from typing import Dict, List, Protocol, Tuple


@dataclass(frozen=True)
class EncodedText:
    values: List[float]
    cache_key: str
    dim: int
    encoder_version: str


class TextEncoder(Protocol):
    dim: int
    version: str

    def encode(self, text: str) -> EncodedText:
        ...

    def encode_many(self, texts: List[str]) -> List[EncodedText]:
        ...


class HashingTextEncoder:
    def __init__(self, dim: int = 512, version: str = "hashing-text-v2") -> None:
        self.dim = dim
        self.version = version
        self._cache: Dict[str, EncodedText] = {}

    def encode(self, text: str) -> EncodedText:
        cache_key = _cache_key(self.version, self.dim, text)
        if cache_key in self._cache:
            return self._cache[cache_key]
        vector = [0.0 for _ in range(self.dim)]
        for token in _tokenize(text):
            digest = hashlib.sha256(f"{self.version}:{token}".encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        normalized = l2_normalize(vector)
        encoded = EncodedText(
            values=normalized,
            cache_key=cache_key,
            dim=self.dim,
            encoder_version=self.version,
        )
        self._cache[cache_key] = encoded
        return encoded

    def encode_many(self, texts: List[str]) -> List[EncodedText]:
        return [self.encode(text) for text in texts]


class SentenceTransformerTextEncoder:
    def __init__(
        self,
        *,
        model_name: str = "sentence-transformers/all-mpnet-base-v2",
        output_dim: int = 512,
        projection_seed: int = 20260629,
        device: str | None = None,
        batch_size: int = 32,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is required for the real text encoder. "
                "Install it or use text_encoder.mode=hashing for offline runs."
            ) from exc
        self.model_name = model_name
        self.dim = output_dim
        self.projection_seed = projection_seed
        self.version = f"sentence-transformer:{model_name}:dim{output_dim}:seed{projection_seed}"
        self._model = SentenceTransformer(model_name, device=device)
        self._cache: Dict[str, EncodedText] = {}
        self.batch_size = batch_size

    def encode(self, text: str) -> EncodedText:
        return self.encode_many([text])[0]

    def encode_many(self, texts: List[str]) -> List[EncodedText]:
        result: List[EncodedText | None] = []
        missing_texts: List[str] = []
        missing_keys: List[str] = []
        for text in texts:
            cache_key = _cache_key(self.version, self.dim, text)
            cached = self._cache.get(cache_key)
            result.append(cached)
            if cached is None:
                missing_texts.append(text)
                missing_keys.append(cache_key)
        if missing_texts:
            raw_vectors = self._model.encode(
                missing_texts,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            for text, cache_key, raw in zip(missing_texts, missing_keys, raw_vectors):
                values = [float(value) for value in raw]
                encoded = self._encoded_from_values(text, cache_key, values)
                self._cache[cache_key] = encoded
        return [
            self._cache[_cache_key(self.version, self.dim, text)]
            for text in texts
        ]

    def _encoded_from_values(
        self, text: str, cache_key: str, values: List[float]
    ) -> EncodedText:
        if len(values) != self.dim:
            values = project_to_dimension(
                values,
                output_dim=self.dim,
                seed=self.projection_seed,
            )
        else:
            values = l2_normalize(values)
        encoded = EncodedText(
            values=values,
            cache_key=cache_key,
            dim=self.dim,
            encoder_version=self.version,
        )
        return encoded


def build_text_encoder(config: dict | None) -> TextEncoder:
    config = dict(config or {})
    mode = str(config.get("mode", "hashing"))
    output_dim = int(config.get("output_dim", config.get("dim", 512)))
    if mode == "sentence_transformer":
        return SentenceTransformerTextEncoder(
            model_name=str(
                config.get("model_name", "sentence-transformers/all-mpnet-base-v2")
            ),
            output_dim=output_dim,
            projection_seed=int(config.get("projection_seed", 20260629)),
            device=config.get("device"),
            batch_size=int(config.get("batch_size", 32)),
        )
    if mode == "hashing":
        return HashingTextEncoder(
            dim=output_dim,
            version=str(config.get("version", "hashing-text-v2")),
        )
    raise ValueError(f"unknown text encoder mode: {mode}")


def project_to_dimension(
    values: List[float],
    *,
    output_dim: int,
    seed: int,
) -> List[float]:
    if len(values) == output_dim:
        return l2_normalize([float(value) for value in values])
    projections = _projection_map(len(values), output_dim, seed)
    projected = [0.0 for _ in range(output_dim)]
    scale = math.sqrt(max(1, len(values)) / max(1, output_dim))
    for value, (index, sign) in zip(values, projections):
        projected[index] += sign * float(value) / scale
    return l2_normalize(projected)


_PROJECTION_CACHE: Dict[Tuple[int, int, int], List[Tuple[int, float]]] = {}


def _projection_map(input_dim: int, output_dim: int, seed: int) -> List[Tuple[int, float]]:
    key = (input_dim, output_dim, seed)
    if key not in _PROJECTION_CACHE:
        rng = random.Random(seed)
        _PROJECTION_CACHE[key] = [
            (rng.randrange(output_dim), 1.0 if rng.randrange(2) == 0 else -1.0)
            for _ in range(input_dim)
        ]
    return _PROJECTION_CACHE[key]


def l2_normalize(values: List[float]) -> List[float]:
    norm = math.sqrt(sum(float(value) * float(value) for value in values))
    if norm == 0.0:
        return values
    return [float(value) / norm for value in values]


def _cache_key(version: str, dim: int, text: str) -> str:
    return hashlib.sha256(
        f"{version}|{dim}|{' '.join(_tokenize(text))}".encode("utf-8")
    ).hexdigest()


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())
