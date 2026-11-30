"""In-memory cosine-similarity vector store with on-disk persistence.

Small and dependency-light on purpose; the interface mirrors what you'd swap for
pgvector or OpenSearch k-NN in production.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .chunking import Chunk


class VectorStore:
    def __init__(self, dim: int, embedder_name: str = "hashing") -> None:
        self.dim = dim
        self.embedder_name = embedder_name
        self._chunks: list[Chunk] = []
        self._ids: dict[str, int] = {}
        self._vectors = np.zeros((0, dim), dtype=np.float32)

    def __len__(self) -> int:
        return len(self._chunks)

    @property
    def chunks(self) -> list[Chunk]:
        return list(self._chunks)

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        if len(chunks) and vectors.shape[1] != self.dim:
            raise ValueError(f"expected vectors of dim {self.dim}, got {vectors.shape[1]}")
        new_rows = []
        for chunk, vec in zip(chunks, vectors, strict=True):
            if chunk.chunk_id in self._ids:  # upsert
                idx = self._ids[chunk.chunk_id]
                self._chunks[idx] = chunk
                self._vectors[idx] = vec
            else:
                self._ids[chunk.chunk_id] = len(self._chunks) + len(new_rows)
                new_rows.append((chunk, vec))
        if new_rows:
            self._chunks.extend(c for c, _ in new_rows)
            self._vectors = np.vstack([self._vectors, np.stack([v for _, v in new_rows])])

    def delete_doc(self, doc_id: str) -> int:
        keep = [i for i, c in enumerate(self._chunks) if c.doc_id != doc_id]
        removed = len(self._chunks) - len(keep)
        self._chunks = [self._chunks[i] for i in keep]
        self._vectors = self._vectors[keep] if keep else np.zeros((0, self.dim), np.float32)
        self._ids = {c.chunk_id: i for i, c in enumerate(self._chunks)}
        return removed

    def search(self, query: np.ndarray, k: int = 4) -> list[tuple[Chunk, float]]:
        if not self._chunks:
            return []
        q = query / (np.linalg.norm(query) or 1.0)
        norms = np.linalg.norm(self._vectors, axis=1)
        norms[norms == 0] = 1.0
        scores = (self._vectors @ q) / norms
        top = np.argsort(-scores)[:k]
        return [(self._chunks[i], float(scores[i])) for i in top]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        np.save(path / "vectors.npy", self._vectors)
        meta = {
            "dim": self.dim,
            "embedder": self.embedder_name,
            "chunks": [asdict(c) for c in self._chunks],
        }
        (path / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> VectorStore:
        path = Path(path)
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        store = cls(meta["dim"], meta["embedder"])
        chunks = [Chunk(**c) for c in meta["chunks"]]
        store.add(chunks, np.load(path / "vectors.npy"))
        return store
