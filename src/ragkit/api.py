"""FastAPI service exposing ingestion and question answering."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import __version__
from .config import Settings
from .pipeline import RAGPipeline


class IngestRequest(BaseModel):
    doc_id: str = Field(min_length=1, max_length=200, pattern=r"^[\w.\-]+$")
    text: str = Field(min_length=1, max_length=2_000_000)


class IngestResponse(BaseModel):
    doc_id: str
    chunks: int
    pii_redacted: dict[str, int]


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class Source(BaseModel):
    chunk_id: str
    doc_id: str
    section: str
    score: float
    text: str


class QueryResponse(BaseModel):
    answer: str
    citations: list[str]
    sources: list[Source]
    abstained: bool
    blocked: bool
    flags: list[str]
    model: str
    latency_ms: dict[str, float]
    input_tokens: int
    output_tokens: int
    cost_usd: float


def create_app(pipeline: RAGPipeline | None = None) -> FastAPI:
    state: dict[str, RAGPipeline] = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        state["pipe"] = pipeline or RAGPipeline.from_settings(Settings.from_env())
        yield
        state.clear()

    app = FastAPI(title="rag-eval-kit", version=__version__, lifespan=lifespan)

    def pipe() -> RAGPipeline:
        if "pipe" not in state:
            raise HTTPException(503, "pipeline not ready")
        return state["pipe"]

    @app.get("/health")
    def health() -> dict:
        p = pipe()
        return {"status": "ok", "chunks": len(p.store), "model": p.llm.name}

    @app.post("/ingest", response_model=IngestResponse)
    def ingest(req: IngestRequest) -> IngestResponse:
        report = pipe().ingest(req.doc_id, req.text)
        return IngestResponse(**report.__dict__)

    @app.post("/query", response_model=QueryResponse)
    def query(req: QueryRequest) -> QueryResponse:
        ans = pipe().query(req.question)
        return QueryResponse(
            answer=ans.text,
            citations=ans.citations,
            sources=[
                Source(
                    chunk_id=rc.chunk.chunk_id,
                    doc_id=rc.chunk.doc_id,
                    section=rc.chunk.section,
                    score=round(rc.score, 4),
                    text=rc.chunk.text,
                )
                for rc in ans.retrieved
            ],
            abstained=ans.abstained,
            blocked=ans.blocked,
            flags=ans.flags,
            model=ans.generation.model,
            latency_ms={k: round(v, 2) for k, v in ans.latency_ms.items()},
            input_tokens=ans.generation.input_tokens,
            output_tokens=ans.generation.output_tokens,
            cost_usd=ans.generation.cost_usd,
        )

    return app


app = create_app()
