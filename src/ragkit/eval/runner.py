"""Run a golden set through the pipeline, aggregate metrics, and enforce quality gates."""

from __future__ import annotations

import json
import statistics
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..pipeline import RAGPipeline
from .metrics import CaseResult, GoldenCase, score_case

# Metrics where higher is better; everything else in `gates` is an upper bound.
HIGHER_IS_BETTER = {
    "retrieval_recall",
    "mrr",
    "fact_coverage",
    "faithfulness",
    "citation_precision",
    "abstention_accuracy",
}


@dataclass
class EvalReport:
    model: str
    summary: dict[str, float]
    cases: list[CaseResult]
    gate_failures: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.gate_failures

    def to_json(self) -> str:
        return json.dumps(
            {
                "model": self.model,
                "passed": self.passed,
                "summary": self.summary,
                "gate_failures": self.gate_failures,
                "cases": [asdict(c) for c in self.cases],
            },
            indent=2,
        )

    def to_markdown(self) -> str:
        s = self.summary
        lines = [
            f"# RAG evaluation report ({self.model})",
            "",
            f"**Result:** {'PASS' if self.passed else 'FAIL'} - {int(s['cases'])} cases",
            "",
            "| Metric | Value |",
            "|---|---|",
        ]
        for key in (
            "retrieval_recall",
            "mrr",
            "fact_coverage",
            "faithfulness",
            "citation_precision",
            "abstention_accuracy",
        ):
            lines.append(f"| {key} | {s[key]:.3f} |")
        lines += [
            f"| p50_latency_ms | {s['p50_latency_ms']:.1f} |",
            f"| p95_latency_ms | {s['p95_latency_ms']:.1f} |",
            f"| total_tokens | {int(s['total_tokens'])} |",
            f"| total_cost_usd | {s['total_cost_usd']:.4f} |",
            "",
        ]
        if self.gate_failures:
            lines += ["## Gate failures", ""] + [f"- {g}" for g in self.gate_failures] + [""]
        lines += [
            "## Cases",
            "",
            "| id | category | ok | recall | faith | answer |",
            "|---|---|---|---|---|---|",
        ]
        for c in self.cases:
            ok = "yes" if c.abstention_correct else "no"
            rec = "" if c.recall_at_k is None else f"{c.recall_at_k:.2f}"
            fa = "" if c.faithfulness is None else f"{c.faithfulness:.2f}"
            short = c.answer.replace("|", "\\|").replace("\n", " ")
            short = short if len(short) <= 90 else short[:87] + "..."
            lines.append(f"| {c.id} | {c.category} | {ok} | {rec} | {fa} | {short} |")
        return "\n".join(lines) + "\n"


def load_golden(path: str | Path) -> list[GoldenCase]:
    cases = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            cases.append(GoldenCase(**json.loads(line)))
    return cases


def _mean(values: list[float | None]) -> float:
    vals = [v for v in values if v is not None]
    return statistics.fmean(vals) if vals else 0.0


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round(pct / 100 * (len(ordered) - 1))))
    return ordered[idx]


def summarize(results: list[CaseResult]) -> dict[str, float]:
    latencies = [r.latency_ms for r in results]
    return {
        "cases": float(len(results)),
        "retrieval_recall": _mean([r.recall_at_k for r in results]),
        "mrr": _mean([r.reciprocal_rank for r in results]),
        "fact_coverage": _mean([r.fact_coverage for r in results]),
        "faithfulness": _mean([r.faithfulness for r in results]),
        "citation_precision": _mean([r.citation_precision for r in results]),
        "abstention_accuracy": _mean([float(r.abstention_correct) for r in results]),
        "p50_latency_ms": _percentile(latencies, 50),
        "p95_latency_ms": _percentile(latencies, 95),
        "total_tokens": float(sum(r.input_tokens + r.output_tokens for r in results)),
        "total_cost_usd": sum(r.cost_usd for r in results),
    }


def check_gates(
    summary: dict[str, float],
    gates: dict[str, float],
    baseline: dict[str, float] | None = None,
    max_regression: float = 0.02,
) -> list[str]:
    """Absolute thresholds, plus "no metric may drop more than max_regression vs baseline"."""
    failures = []
    for metric, limit in gates.items():
        value = summary.get(metric)
        if value is None:
            failures.append(f"{metric}: missing from summary")
        elif metric in HIGHER_IS_BETTER and value < limit:
            failures.append(f"{metric}: {value:.3f} < threshold {limit:.3f}")
        elif metric not in HIGHER_IS_BETTER and value > limit:
            failures.append(f"{metric}: {value:.3f} > limit {limit:.3f}")
    if baseline:
        for metric in HIGHER_IS_BETTER:
            if metric in baseline and summary.get(metric, 0.0) < baseline[metric] - max_regression:
                failures.append(
                    f"{metric}: regressed to {summary[metric]:.3f} "
                    f"from baseline {baseline[metric]:.3f}"
                )
    return failures


def run_eval(
    pipeline: RAGPipeline,
    cases: list[GoldenCase],
    gates: dict[str, float] | None = None,
    baseline: dict[str, float] | None = None,
) -> EvalReport:
    results = [score_case(case, pipeline.query(case.question)) for case in cases]
    summary = summarize(results)
    failures = check_gates(summary, gates or {}, baseline)
    return EvalReport(pipeline.llm.name, summary, results, failures)
