"""Shared text utilities: tokenization, light stemming, sentence splitting."""

from __future__ import annotations

import re

_TOKEN = re.compile(r"[a-z0-9]+")
_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
_CITATION = re.compile(r"\[(\d+)\]")

STOPWORDS = frozenset(
    """a an and are as at be by can do does for from has have how i if in into is it its
    me my of on or our should so than that the their them then there these this to was
    we what when where which who why will with you your""".split()
)


def stem(token: str) -> str:
    """Tiny suffix stemmer so rotate/rotates/rotated/rotating share one form."""
    if len(token) <= 3 or token.isdigit():
        return token
    for suffix in ("ing", "ed", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            token = token[: -len(suffix)]
            if suffix != "s" and len(token) > 3 and token[-1] == token[-2]:
                token = token[:-1]  # running -> run
            break
    if token.endswith("e") and len(token) > 3:
        token = token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    """Lowercased, stop-word-filtered, lightly stemmed content tokens."""
    return [stem(t) for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE.split(text) if s and s.strip()]


def strip_citations(text: str) -> str:
    return _CITATION.sub("", text).strip()


def find_citations(text: str) -> list[int]:
    return [int(n) for n in _CITATION.findall(text)]
