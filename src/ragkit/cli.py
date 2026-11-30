"""Command line: `ragkit ingest | ask | eval | serve`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import Settings
from .eval import load_golden, run_eval
from .pipeline import RAGPipeline


def _cmd_ingest(args: argparse.Namespace, settings: Settings) -> int:
    pipe = RAGPipeline.from_settings(settings)
    reports = pipe.ingest_dir(args.docs or settings.docs_dir)
    pipe.store.save(settings.index_dir)
    for r in reports:
        pii = f"  pii={r.pii_redacted}" if r.pii_redacted else ""
        print(f"{r.doc_id}: {r.chunks} chunks{pii}")
    print(f"index: {len(pipe.store)} chunks -> {settings.index_dir}")
    return 0


def _cmd_ask(args: argparse.Namespace, settings: Settings) -> int:
    ans = RAGPipeline.from_settings(settings).query(args.question)
    print(ans.text)
    for cid in ans.citations:
        print(f"  - {cid}")
    if ans.flags:
        print(f"flags: {', '.join(ans.flags)}")
    print(
        f"[{ans.generation.model}] {ans.latency_ms['total']:.1f} ms, "
        f"{ans.generation.input_tokens + ans.generation.output_tokens} tokens, "
        f"${ans.generation.cost_usd:.5f}"
    )
    return 0


def _cmd_eval(args: argparse.Namespace, settings: Settings) -> int:
    pipe = RAGPipeline.from_settings(settings)
    cases = load_golden(args.golden)
    gates = json.loads(Path(args.gates).read_text()) if args.gates else {}
    baseline = None
    if args.baseline and Path(args.baseline).exists() and not args.update_baseline:
        baseline = json.loads(Path(args.baseline).read_text())

    report = run_eval(pipe, cases, gates, baseline)

    out = Path(args.report_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval_report.json").write_text(report.to_json(), encoding="utf-8")
    (out / "eval_report.md").write_text(report.to_markdown(), encoding="utf-8")

    if args.update_baseline and args.baseline:
        keep = {k: round(v, 4) for k, v in report.summary.items() if "latency" not in k}
        Path(args.baseline).write_text(json.dumps(keep, indent=2) + "\n", encoding="utf-8")
        print(f"baseline updated: {args.baseline}")

    s = report.summary
    print(f"model: {report.model}   cases: {int(s['cases'])}")
    for k in ("retrieval_recall", "mrr", "fact_coverage", "faithfulness",
              "citation_precision", "abstention_accuracy"):
        print(f"  {k:<20} {s[k]:.3f}")
    print(f"  {'p95_latency_ms':<20} {s['p95_latency_ms']:.1f}")
    print(f"  {'total_cost_usd':<20} {s['total_cost_usd']:.4f}")
    print(f"report: {out / 'eval_report.md'}")
    if report.passed:
        print("QUALITY GATE: PASS")
        return 0
    print("QUALITY GATE: FAIL")
    for f in report.gate_failures:
        print(f"  - {f}")
    return 1


def _cmd_serve(args: argparse.Namespace, settings: Settings) -> int:
    import uvicorn

    uvicorn.run("ragkit.api:app", host=args.host, port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ragkit", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("ingest", help="chunk, redact and index a folder of documents")
    p.add_argument("--docs", help="folder of .md/.txt files (default: RAGKIT_DOCS_DIR)")
    p.set_defaults(func=_cmd_ingest)

    p = sub.add_parser("ask", help="ask one question")
    p.add_argument("question")
    p.set_defaults(func=_cmd_ask)

    p = sub.add_parser("eval", help="run the golden set and enforce quality gates")
    p.add_argument("--golden", default="data/eval/golden.jsonl")
    p.add_argument("--gates", default="eval/gates.json")
    p.add_argument("--baseline", default="eval/baseline.json")
    p.add_argument("--report-dir", default="reports")
    p.add_argument("--update-baseline", action="store_true",
                   help="write this run's metrics as the new baseline")
    p.set_defaults(func=_cmd_eval)

    p = sub.add_parser("serve", help="run the HTTP API")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=_cmd_serve)

    args = parser.parse_args(argv)
    return args.func(args, Settings.from_env())


if __name__ == "__main__":
    sys.exit(main())
