from __future__ import annotations

import unicodedata

# Question scaffolding and other high-frequency English words are poor evidence of
# topical relevance. Other scripts are left untouched so multilingual terms remain
# searchable.
ENGLISH_STOP_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "by",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "hers",
        "him",
        "his",
        "how",
        "i",
        "in",
        "is",
        "it",
        "its",
        "me",
        "my",
        "of",
        "on",
        "or",
        "our",
        "ours",
        "she",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "these",
        "they",
        "this",
        "those",
        "to",
        "us",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
        "you",
        "your",
        "yours",
    }
)


def content_tokens(text: str) -> list[str]:
    values: list[str] = []
    current: list[str] = []
    for character in text.casefold():
        category = unicodedata.category(character)
        if category[0] in {"L", "N", "M"} or character == "_":
            current.append(character)
        elif current:
            values.append("".join(current))
            current = []
    if current:
        values.append("".join(current))
    return [token for token in values if len(token) > 1 and token not in ENGLISH_STOP_WORDS]


def lexical_coverage(query: str, passage: str) -> float:
    query_terms = set(content_tokens(query))
    if not query_terms:
        return 0.0
    passage_terms = set(content_tokens(passage))
    return len(query_terms & passage_terms) / len(query_terms)
