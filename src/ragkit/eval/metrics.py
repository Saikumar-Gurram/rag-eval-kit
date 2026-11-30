"""Per-question metrics.

Retrieval:  recall@k and reciprocal rank against the documents that hold the answer.
Answer:     fact coverage (expected facts present), faithfulness (each answer sentence is
            supported by the retrieved context), citation precision.
Behaviour:  abstention correctness, i.e. answer when answerable, say "I don't know" or
            block when not.

Faithfulness here is a lexical-support proxy: a sentence counts as supported when most of
its content tokens appear in the retrieved context. It is cheap, deterministic and good at
catching ungrounded additions; an LLM-as-judge score can be layered on top for paraphrase-
heavy models.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..pipeline import Answer
from ..text import sentences, strip_citations, tokenize

SUPPORT_THRESHOLD = 0.6


@dataclass(frozen=True)
class GoldenCase:
    id: str
    question: str
    answerable: bool = True
    expected_sources: list[str] = field(default_factory=list)
    expected_facts: list[str] = field(default_factory=list)
    category: str = "factual"


@dataclass
class CaseResult:
    id: str
    category: str
    answerable: bool
    question: str
    answer: str
    abstained: bool
    abstention_correct: bool
    recall_at_k: float | None
    reciprocal_rank: float | None
    fact_coverage: float | None
    faithfulness: float | None
    citation_precision: float | None
    latency_ms: float
    input_tokens: int
    output_tokens: int
    cost_usd: float
    flags: list[str]


def _norm(s: str) -> str:
    return " ".join(s.lower().split())


def faithfulness(answer_text: str, context: str) -> float:
    ctx_terms = set(tokenize(context))
    sents = [s for s in sentences(strip_citations(answer_text)) if tokenize(s)]
    if not sents:
        return 1.0
    supported = 0
    for s in sents:
        terms = tokenize(s)
        if sum(t in ctx_terms for t in terms) / len(terms) >= SUPPORT_THRESHOLD:
            supported += 1
    return supported / len(sents)


def score_case(case: GoldenCase, ans: Answer) -> CaseResult:
    retrieved_docs = [rc.chunk.doc_id for rc in ans.retrieved]
    expected = set(case.expected_sources)

    recall = rr = coverage = faith = cite_p = None
    if case.answerable and expected:
        recall = len(expected & set(retrieved_docs)) / len(expected)
        rr = next((1.0 / (i + 1) for i, d in enumerate(retrieved_docs) if d in expected), 0.0)
    if case.answerable:
        if case.expected_facts:
            text = _norm(ans.text)
            coverage = sum(_norm(f) in text for f in case.expected_facts) / len(
                case.expected_facts
            )
        if not ans.abstained:
            context = "\n".join(rc.chunk.text for rc in ans.retrieved)
            faith = faithfulness(ans.text, context)
            if ans.citations:
                cited_docs = [c.split("#", 1)[0] for c in ans.citations]
                cite_p = sum(d in expected for d in cited_docs) / len(cited_docs)
            else:
                cite_p = 0.0  # an answer with no citations is not verifiable

    return CaseResult(
        id=case.id,
        category=case.category,
        answerable=case.answerable,
        question=case.question,
        answer=ans.text,
        abstained=ans.abstained,
        abstention_correct=(not ans.abstained) if case.answerable else ans.abstained,
        recall_at_k=recall,
        reciprocal_rank=rr,
        fact_coverage=coverage,
        faithfulness=faith,
        citation_precision=cite_p,
        latency_ms=ans.latency_ms["total"],
        input_tokens=ans.generation.input_tokens,
        output_tokens=ans.generation.output_tokens,
        cost_usd=ans.generation.cost_usd,
        flags=ans.flags,
    )
