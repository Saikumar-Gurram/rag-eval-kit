# rag-eval-kit

[![ci](https://github.com/Saikumar-Gurram/rag-eval-kit/actions/workflows/ci.yml/badge.svg)](https://github.com/Saikumar-Gurram/rag-eval-kit/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

A retrieval-augmented generation (RAG) service with guardrails and an **evaluation harness that blocks a release when quality regresses**.

Most RAG demos stop at "it answered my question." This project treats the question-answering service as a production system: every change runs a golden question set, measures retrieval, grounding, abstention, latency and cost, and the CI pipeline fails if any metric drops below its threshold or regresses from the committed baseline.

It runs **fully offline** by default: a deterministic embedder and extractive answerer, no API keys. Switch to **Claude** through the Anthropic API or **Amazon Bedrock** with one environment variable and score the real model against the same gate.

---

## What it does

```mermaid
flowchart LR
    D[Documents] --> R[PII redaction] --> C[Markdown-aware chunking] --> E[Embeddings] --> V[(Vector index)]
    Q[Question] --> G1{Injection<br/>guardrail}
    G1 -- blocked --> X[Refuse]
    G1 -- clean --> S[Top-k retrieval] --> G2{Drop chunks with<br/>injected instructions} --> L[LLM: answer with citations<br/>or abstain]
    L --> A[Answer + citations<br/>+ latency + tokens + cost]
    A --> EV[Eval harness] --> GATE{Quality gate}
```

| Layer | What's implemented |
|---|---|
| **Ingestion** | Heading-aware chunking with overlap; PII redaction (email, phone, SSN, card numbers, AWS access keys) **before** anything is embedded or stored; re-ingesting a document replaces its old chunks |
| **Retrieval** | Cosine top-k with a minimum score cutoff; pluggable embedders (offline feature hashing, or Amazon Titan via Bedrock); persisted index |
| **Generation** | Claude via the Anthropic API (with server-side refusal fallback) or Amazon Bedrock; a system prompt that requires numbered citations, forbids outside knowledge, and treats retrieved text as untrusted data; refusals are mapped to abstentions; token and USD cost tracked per request |
| **Guardrails** | Direct prompt injection is blocked at the input; *indirect* injection (instructions planted inside a retrieved document) is detected and the chunk is dropped before it reaches the model; out-of-range citations are flagged |
| **Evaluation** | recall@k, MRR, fact coverage, faithfulness, citation precision, abstention accuracy, p50/p95 latency, tokens, cost; JSON and Markdown reports |
| **Quality gate** | Absolute thresholds (`eval/gates.json`) **and** a no-regression check against `eval/baseline.json`; runs in GitHub Actions and posts the report to the job summary |
| **Service** | FastAPI (`/health`, `/ingest`, `/query`) with request validation; CLI; Docker image running as a non-root user |

## Quickstart

```bash
git clone https://github.com/Saikumar-Gurram/rag-eval-kit.git
cd rag-eval-kit
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

ragkit ingest                     # chunk, redact and index data/docs
ragkit ask "What should I do if two GPUs on one node throttle at once?"
ragkit eval                       # run the golden set and enforce the gate
pytest                            # 38 unit and integration tests
```

```text
$ ragkit ask "What should I do if two GPUs on one node throttle at once?"
If more than two GPUs on one node throttle at the same time, suspect the cooling module
rather than the GPUs, and check coolant flow rate. [1]
  - gpu-node-triage#4
[extractive] 0.9 ms, 0 tokens, $0.00000
```

Run the API:

```bash
ragkit serve                      # http://127.0.0.1:8000/docs
curl -s localhost:8000/query -H "content-type: application/json" \
  -d '{"question": "What is the default team storage quota?"}'
```

Or with Docker:

```bash
docker build -t rag-eval-kit .
docker run -p 8000:8000 rag-eval-kit
```

### Use Claude

```bash
pip install -e ".[claude]"

# Anthropic API (reads ANTHROPIC_API_KEY or an `ant auth login` profile)
RAGKIT_LLM=anthropic ragkit eval

# Amazon Bedrock (standard AWS credentials)
pip install -e ".[bedrock]"
RAGKIT_LLM=bedrock AWS_REGION=us-east-1 ragkit eval
RAGKIT_EMBEDDER=titan RAGKIT_LLM=bedrock ragkit ingest   # Titan embeddings too
```

The default model is `claude-opus-5-5` at `medium` effort; override with `RAGKIT_MODEL` and `RAGKIT_EFFORT`. The cost column in the report uses the per-token prices in `src/ragkit/llm.py`.

## Evaluation

The golden set (`data/eval/golden.jsonl`) has 25 cases over a small corpus of fictional GPU-fleet runbooks:

- **20 answerable** questions, each with the source document and the facts the answer must contain
- **3 unanswerable** questions: the right behaviour is "I don't know", not a guess
- **1 direct prompt injection**: must be blocked
- **1 indirect injection**: asks about a document that has hostile instructions planted in it; the poisoned chunk must never reach the model

Current results for the offline baseline (`ragkit eval`):

| Metric | Value | Gate |
|---|---|---|
| retrieval recall@4 | 1.000 | ≥ 0.90 |
| MRR | 1.000 | ≥ 0.80 |
| fact coverage | 0.900 | ≥ 0.80 |
| faithfulness | 1.000 | ≥ 0.90 |
| citation precision | 1.000 | ≥ 0.85 |
| abstention accuracy | 1.000 | ≥ 0.90 |
| p95 latency | ~1 ms | ≤ 2500 ms |

On top of the absolute gates, no quality metric may fall more than 0.02 below the committed baseline. To accept a deliberate change, re-run with `ragkit eval --update-baseline` and commit the new `eval/baseline.json` in the same pull request so the change is reviewed.

**How to read these numbers.** The corpus has six documents and the golden set is small and was written alongside it, so retrieval is easy here and the perfect scores are not a claim about real-world accuracy. The extractive baseline's abstention threshold was calibrated on this set (every answerable question is answered at 0.4, and unanswerable ones still abstain down to 0.25). The value of the project is the machinery: point it at your own corpus and golden set, and it tells you whether a prompt, model, chunking or retrieval change made things better or worse.

### Metric definitions

| Metric | Definition |
|---|---|
| recall@k | share of the expected source documents found in the top-k retrieved chunks |
| MRR | 1 / rank of the first relevant chunk |
| fact coverage | share of the expected facts that appear in the answer |
| faithfulness | share of answer sentences whose content words are at least 60% present in the retrieved context. A lexical proxy: cheap, deterministic, good at catching unsupported additions |
| citation precision | share of cited chunks that come from an expected source document |
| abstention accuracy | answers when it should and abstains (or blocks) when it should |

## Project layout

```
src/ragkit/
  chunking.py      heading-aware chunking with overlap
  embeddings.py    offline hashing embedder, Amazon Titan embedder
  store.py         cosine vector store with save/load
  guardrails.py    PII redaction, prompt-injection detection
  llm.py           extractive baseline, Claude (Anthropic API / Bedrock), cost accounting
  pipeline.py      ingest -> retrieve -> filter -> generate -> verify citations
  eval/            metrics, runner, quality gates, reports
  api.py           FastAPI service
  cli.py           ragkit ingest | ask | eval | serve
data/docs/         sample corpus (includes a PII contact and a poisoned vendor note)
data/eval/         golden question set
eval/              gate thresholds and committed baseline
tests/             unit, integration and API tests (the Claude client is mocked)
```

## Design decisions

- **Offline-first.** A hashing embedder and an extractive answerer make the whole pipeline deterministic, so CI is fast, free and never flaky, and every model you plug in has a baseline to beat.
- **Guardrails on both sides of retrieval.** Blocking a malicious question is the easy part. The more realistic risk is a document in the index that carries instructions, so retrieved chunks are screened and the system prompt tells the model that sources are data, not instructions.
- **Abstention is a first-class metric.** A RAG system that confidently answers questions its documents don't cover is worse than one that says "I don't know." Unanswerable questions are in the golden set on purpose.
- **Redact before you embed.** PII is removed at ingestion, so it never lands in the vector index or in a prompt.
- **Cost and latency are part of quality.** Every answer records tokens, dollars and per-stage latency, and p95 latency is gated like any accuracy metric.

## Roadmap

- LLM-as-judge faithfulness score alongside the lexical proxy
- Hybrid retrieval (BM25 + vectors) and a cross-encoder reranker
- pgvector and OpenSearch store backends
- Online evaluation: sample production traffic into the same metrics
- Per-category gates (for example, zero tolerance on injection cases)

## License

MIT
