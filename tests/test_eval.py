import json

from conftest import GOLDEN, ROOT

from ragkit.eval import check_gates, load_golden, run_eval
from ragkit.eval.metrics import faithfulness


def test_golden_set_passes_committed_gates(pipeline):
    gates = json.loads((ROOT / "eval" / "gates.json").read_text())
    report = run_eval(pipeline, load_golden(GOLDEN), gates)
    assert report.passed, report.gate_failures
    assert report.summary["cases"] == len(load_golden(GOLDEN))


def test_gate_fails_on_threshold_and_regression():
    summary = {"faithfulness": 0.80, "abstention_accuracy": 0.95, "p95_latency_ms": 3000.0}
    gates = {"faithfulness": 0.9, "p95_latency_ms": 2500}
    baseline = {"abstention_accuracy": 1.0}
    failures = check_gates(summary, gates, baseline, max_regression=0.02)
    assert any(f.startswith("faithfulness") for f in failures)
    assert any(f.startswith("p95_latency_ms") for f in failures)
    assert any("regressed" in f and f.startswith("abstention_accuracy") for f in failures)


def test_faithfulness_flags_unsupported_sentences():
    ctx = "GPUs begin thermal throttling at 87 degrees Celsius."
    assert faithfulness("GPUs begin thermal throttling at 87 degrees Celsius. [1]", ctx) == 1.0
    mixed = "GPUs begin throttling at 87 degrees. Replace every GPU in the rack immediately."
    assert faithfulness(mixed, ctx) == 0.5


def test_report_renders(pipeline):
    report = run_eval(pipeline, load_golden(GOLDEN)[:3])
    md = report.to_markdown()
    assert "| retrieval_recall |" in md
    data = json.loads(report.to_json())
    assert len(data["cases"]) == 3
