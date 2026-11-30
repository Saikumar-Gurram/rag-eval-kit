"""Embedding backends.

``HashingEmbedder`` is a dependency-free, deterministic embedder (feature hashing over
unigrams and bigrams). It keeps the project runnable offline and in CI. ``TitanEmbedder``
calls Amazon Titan Text Embeddings through Bedrock for production-quality vectors.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from typing import Protocol

import numpy as np

from .text import tokenize


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


def _hash64(feature: str) -> int:
    # Python's built-in hash() is salted per process; blake2b is stable across runs.
    return int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "little")


class HashingEmbedder:
    name = "hashing"

    def __init__(self, dim: int = 4096) -> None:
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            toks = tokenize(text)
            feats = Counter(toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:], strict=False)])
            for feat, count in feats.items():
                h = _hash64(feat)
                sign = 1.0 if (h >> 63) & 1 else -1.0
                out[row, h % self.dim] += sign * (1.0 + math.log(count))
            norm = float(np.linalg.norm(out[row]))
            if norm > 0:
                out[row] /= norm
        return out


class TitanEmbedder:
    """Amazon Titan Text Embeddings V2 via the Bedrock runtime (requires boto3 + AWS creds)."""

    name = "titan"

    def __init__(
        self,
        region: str = "us-east-1",
        model_id: str = "amazon.titan-embed-text-v2:0",
        dim: int = 1024,
    ) -> None:
        import boto3  # optional dependency

        self._client = boto3.client("bedrock-runtime", region_name=region)
        self.model_id = model_id
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            body = json.dumps({"inputText": text, "dimensions": self.dim, "normalize": True})
            resp = self._client.invoke_model(modelId=self.model_id, body=body)
            out[i] = np.asarray(json.loads(resp["body"].read())["embedding"], dtype=np.float32)
        return out


def make_embedder(name: str, region: str = "us-east-1") -> Embedder:
    if name == "hashing":
        return HashingEmbedder()
    if name == "titan":
        return TitanEmbedder(region=region)
    raise ValueError(f"unknown embedder: {name!r}")
