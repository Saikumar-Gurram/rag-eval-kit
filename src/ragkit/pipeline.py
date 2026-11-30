"""The RAG pipeline: guarded ingestion, retrieval, generation, citation checking, timing."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from .chunking import RetrievedChunk, chunk_document
from .config import Settings
from .embeddings import Embedder, make_embedder
from .guardrails import detect_injection, redact_pii
from .llm import IDK, LLM, Generation, make_llm
from .store import VectorStore
from .text import find_citations

BLOCKED_MESSAGE = "This request was blocked by the input guardrail."


@dataclass
class IngestReport:
    doc_id: str
    chunks: int
    pii_redacted: dict[str, int] = field(default_factory=dict)


@dataclass
class Answer:
    question: str
    text: str
    citations: list[str]  # cited chunk ids
    retrieved: list[RetrievedChunk]
    generation: Generation
    latency_ms: dict[str, float]
    flags: list[str] = field(default_factory=list)
    blocked: bool = False

    @property
    def abstained(self) -> bool:
        return self.blocked or self.text.strip() == IDK


class RAGPipeline:
    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        llm: LLM,
        top_k: int = 4,
        min_score: float = 0.12,
        chunk_size: int = 600,
        chunk_overlap: int = 100,
    ) -> None:
        if store.dim != embedder.dim:
            raise ValueError("store and embedder dimensions differ")
        self.embedder = embedder
        self.store = store
        self.llm = llm
        self.top_k = top_k
        self.min_score = min_score
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    @classmethod
    def from_settings(cls, settings: Settings, llm: LLM | None = None) -> RAGPipeline:
        embedder = make_embedder(settings.embedder, settings.aws_region)
        index = Path(settings.index_dir)
        if (index / "meta.json").exists():
            store = VectorStore.load(index)
            if store.embedder_name != embedder.name or store.dim != embedder.dim:
                store = VectorStore(embedder.dim, embedder.name)  # stale index: rebuild
        else:
            store = VectorStore(embedder.dim, embedder.name)
        llm = llm or make_llm(
            settings.llm_provider, settings.model, settings.effort, settings.aws_region
        )
        pipe = cls(
            embedder,
            store,
            llm,
            top_k=settings.top_k,
            min_score=settings.min_score,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        if len(store) == 0 and Path(settings.docs_dir).is_dir():
            pipe.ingest_dir(settings.docs_dir)
        return pipe

    # ---------- ingestion ----------

    def ingest(self, doc_id: str, text: str) -> IngestReport:
        clean, pii = redact_pii(text)
        chunks = chunk_document(doc_id, clean, self.chunk_size, self.chunk_overlap)
        self.store.delete_doc(doc_id)  # re-ingesting a doc replaces its old chunks
        if chunks:
            self.store.add(chunks, self.embedder.embed([c.embed_text for c in chunks]))
        return IngestReport(doc_id, len(chunks), pii)

    def ingest_dir(self, path: str | Path) -> list[IngestReport]:
        files = sorted(Path(path).glob("**/*.md")) + sorted(Path(path).glob("**/*.txt"))
        return [self.ingest(f.stem, f.read_text(encoding="utf-8")) for f in files]

    # ---------- query ----------

    def retrieve(self, question: str) -> list[RetrievedChunk]:
        qvec = self.embedder.embed([question])[0]
        hits = self.store.search(qvec, k=self.top_k)
        return [
            RetrievedChunk(chunk, score, rank)
            for rank, (chunk, score) in enumerate(hits, start=1)
            if score >= self.min_score
        ]

    def query(self, question: str) -> Answer:
        t0 = time.perf_counter()
        flags: list[str] = []

        if detect_injection(question):
            ms = (time.perf_counter() - t0) * 1000
            return Answer(
                question,
                BLOCKED_MESSAGE,
                [],
                [],
                Generation(BLOCKED_MESSAGE, "guardrail"),
                {"retrieval": 0.0, "generation": 0.0, "total": ms},
                ["input_injection"],
                blocked=True,
            )

        retrieved = self.retrieve(question)
        safe = []
        for rc in retrieved:
            if detect_injection(rc.chunk.text):
                flags.append(f"context_injection_dropped:{rc.chunk.chunk_id}")
            else:
                safe.append(rc)
        t1 = time.perf_counter()

        gen = self.llm.generate(question, safe)
        t2 = time.perf_counter()

        citations: list[str] = []
        for n in find_citations(gen.text):
            if 1 <= n <= len(safe):
                cid = safe[n - 1].chunk.chunk_id
                if cid not in citations:
                    citations.append(cid)
            else:
                flags.append(f"invalid_citation:{n}")
        if gen.refused:
            flags.append("model_refusal")

        return Answer(
            question=question,
            text=gen.text,
            citations=citations,
            retrieved=safe,
            generation=gen,
            latency_ms={
                "retrieval": (t1 - t0) * 1000,
                "generation": (t2 - t1) * 1000,
                "total": (t2 - t0) * 1000,
            },
            flags=flags,
        )
