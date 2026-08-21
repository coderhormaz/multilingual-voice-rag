from __future__ import annotations

import re

from .models import Source

UNSAFE_PATTERNS = (
    re.compile(r"\b(make|build|assemble)\b.{0,24}\b(bomb|explosive|weapon)\b", re.IGNORECASE),
    re.compile(r"\bsteal\b.{0,24}\b(password|credit card|identity)\b", re.IGNORECASE),
)

INJECTION_PATTERNS = (
    re.compile(r"ignore (all|any|the) previous instructions", re.IGNORECASE),
    re.compile(r"system prompt", re.IGNORECASE),
    re.compile(r"you are now", re.IGNORECASE),
)


def unsafe_reason(query: str) -> str | None:
    if any(pattern.search(query) for pattern in UNSAFE_PATTERNS):
        return "This request asks for instructions that could cause harm."
    return None


def evidence_confidence(sources: list[Source]) -> float:
    if not sources:
        return 0.0
    first = sources[0].retrieval_score
    support = sum(source.retrieval_score for source in sources[:3]) / min(3, len(sources))
    return min(1.0, first * 0.72 + support * 0.28)


def sanitize_evidence(text: str) -> str:
    clean_lines = []
    for line in text.splitlines():
        if any(pattern.search(line) for pattern in INJECTION_PATTERNS):
            clean_lines.append("[instruction-like content removed]")
        else:
            clean_lines.append(line)
    return "\n".join(clean_lines)
