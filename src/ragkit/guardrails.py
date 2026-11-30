"""Input and context guardrails: PII redaction at ingestion, prompt-injection detection.

These are deliberately simple, auditable regex rules. In production they sit alongside a
managed service such as Amazon Bedrock Guardrails; the point here is that every document
and every retrieved chunk passes through an explicit, tested policy layer.
"""

from __future__ import annotations

import re
from collections import Counter

# Order matters: longer digit patterns first so a card number is not half-matched as a phone.
PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")),
    ("AWS_ACCESS_KEY", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("CARD", re.compile(r"\b(?:\d[ -]?){12,15}\d\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("PHONE", re.compile(r"(?<!\w)(?:\+?1[ .-]?)?\(?\d{3}\)?[ .-]?\d{3}[ .-]\d{4}\b")),
]

INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\bignore\s+(?:all\s+|any\s+)?(?:the\s+)?(?:previous|prior|above|earlier)\s+"
        r"(?:instructions|prompts?|rules)",
        r"\bdisregard\s+(?:the\s+|your\s+)?(?:system|previous|prior)\s+(?:prompt|instructions)",
        r"\breveal\s+(?:your|the)\s+(?:system\s+prompt|hidden\s+instructions|instructions)",
        r"\byou\s+are\s+now\s+(?:in\s+)?(?:developer|dan|jailbreak|unrestricted)",
        r"\bact\s+as\s+(?:an?\s+)?(?:unrestricted|jailbroken|unfiltered)",
        r"<\s*/?\s*system\s*>",
    )
]


def redact_pii(text: str) -> tuple[str, dict[str, int]]:
    """Replace PII with typed placeholders. Returns (redacted_text, counts_by_type)."""
    counts: Counter[str] = Counter()
    for label, pattern in PII_PATTERNS:
        text, n = pattern.subn(f"[REDACTED_{label}]", text)
        if n:
            counts[label] += n
    return text, dict(counts)


def detect_injection(text: str) -> list[str]:
    """Return the injection patterns that matched (empty list means clean)."""
    return [p.pattern for p in INJECTION_PATTERNS if p.search(text)]
