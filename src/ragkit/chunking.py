"""Markdown-aware chunking: split on headings, then pack paragraphs into overlapping windows."""

from __future__ import annotations

import re
from dataclasses import dataclass

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    section: str
    text: str

    @property
    def embed_text(self) -> str:
        """Text used for embedding: the section heading adds useful context."""
        return f"{self.section}\n{self.text}" if self.section else self.text


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float
    rank: int  # 1-based position in the retrieval results


def _split_sections(text: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, list[str]]] = [("", [])]
    for line in text.splitlines():
        m = _HEADING.match(line)
        if m:
            sections.append((m.group(2).strip(), []))
        else:
            sections[-1][1].append(line)
    joined = [(title, "\n".join(lines).strip()) for title, lines in sections]
    return [(title, body) for title, body in joined if body]


def _tail(text: str, n: int) -> str:
    """Last ~n characters of text, starting at a word boundary."""
    if n <= 0 or len(text) <= n:
        return text if n > 0 else ""
    cut = text[-n:]
    space = cut.find(" ")
    return cut[space + 1 :] if space != -1 else cut


def _pieces(body: str, chunk_size: int) -> list[str]:
    """Paragraphs, with any paragraph longer than chunk_size split by sentence."""
    out: list[str] = []
    for para in (p.strip() for p in re.split(r"\n\s*\n", body)):
        if not para:
            continue
        if len(para) <= chunk_size:
            out.append(para)
            continue
        buf = ""
        for sent in _SENTENCE.split(para):
            if buf and len(buf) + len(sent) + 1 > chunk_size:
                out.append(buf)
                buf = sent
            else:
                buf = f"{buf} {sent}" if buf else sent
        if buf:
            out.append(buf)
    return out


def chunk_document(
    doc_id: str, text: str, chunk_size: int = 600, overlap: int = 100
) -> list[Chunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be in [0, chunk_size)")

    chunks: list[Chunk] = []

    def emit(section: str, body: str) -> None:
        chunks.append(Chunk(f"{doc_id}#{len(chunks)}", doc_id, section, body.strip()))

    for section, body in _split_sections(text):
        buf = ""
        for piece in _pieces(body, chunk_size):
            if buf and len(buf) + len(piece) + 2 > chunk_size:
                emit(section, buf)
                carry = _tail(buf, overlap)
                buf = f"{carry}\n\n{piece}" if carry else piece
            else:
                buf = f"{buf}\n\n{piece}" if buf else piece
        if buf:
            emit(section, buf)
    return chunks
