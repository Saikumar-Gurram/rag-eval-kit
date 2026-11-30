"""Runtime settings, read from environment variables with safe offline defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default).strip()


@dataclass(frozen=True)
class Settings:
    # Generation backend: "extractive" (offline, deterministic), "anthropic" or "bedrock".
    llm_provider: str = "extractive"
    model: str = "claude-opus-5-5"
    effort: str = "medium"
    # Embedding backend: "hashing" (offline) or "titan" (Amazon Titan via Bedrock).
    embedder: str = "hashing"
    aws_region: str = "us-east-1"
    chunk_size: int = 600
    chunk_overlap: int = 100
    top_k: int = 4
    min_score: float = 0.12
    docs_dir: str = "data/docs"
    index_dir: str = ".ragkit/index"

    @classmethod
    def from_env(cls) -> Settings:
        d = cls()
        return cls(
            llm_provider=_env("RAGKIT_LLM", d.llm_provider).lower(),
            model=_env("RAGKIT_MODEL", d.model),
            effort=_env("RAGKIT_EFFORT", d.effort),
            embedder=_env("RAGKIT_EMBEDDER", d.embedder).lower(),
            aws_region=_env("AWS_REGION", d.aws_region),
            chunk_size=int(_env("RAGKIT_CHUNK_SIZE", str(d.chunk_size))),
            chunk_overlap=int(_env("RAGKIT_CHUNK_OVERLAP", str(d.chunk_overlap))),
            top_k=int(_env("RAGKIT_TOP_K", str(d.top_k))),
            min_score=float(_env("RAGKIT_MIN_SCORE", str(d.min_score))),
            docs_dir=_env("RAGKIT_DOCS_DIR", d.docs_dir),
            index_dir=_env("RAGKIT_INDEX_DIR", d.index_dir),
        )
