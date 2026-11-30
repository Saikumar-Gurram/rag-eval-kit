from pathlib import Path

import pytest

from ragkit.embeddings import HashingEmbedder
from ragkit.llm import ExtractiveLLM
from ragkit.pipeline import RAGPipeline
from ragkit.store import VectorStore

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "data" / "docs"
GOLDEN = ROOT / "data" / "eval" / "golden.jsonl"


@pytest.fixture()
def empty_pipeline() -> RAGPipeline:
    emb = HashingEmbedder()
    return RAGPipeline(emb, VectorStore(emb.dim, emb.name), ExtractiveLLM())


@pytest.fixture(scope="session")
def pipeline() -> RAGPipeline:
    emb = HashingEmbedder()
    pipe = RAGPipeline(emb, VectorStore(emb.dim, emb.name), ExtractiveLLM())
    pipe.ingest_dir(DOCS)
    return pipe
