from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field

from .lexical import content_tokens
from .models import ChunkStrategy

SENTENCE_RE = re.compile(r"(?<=[.!?।؟])\s+")


@dataclass(slots=True)
class PassageRecord:
    passage_id: str
    query_id: int | None
    text: str
    language: str
    source_lang: str = "eng_Latn"
    target_lang: str = ""
    relevance: int | None = None
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(slots=True)
class Chunk:
    chunk_id: str
    passage_id: str
    query_id: int | None
    text: str
    language: str
    source_lang: str
    target_lang: str
    strategy: ChunkStrategy
    parent_text: str | None = None
    relevance: int | None = None
    metadata: dict[str, object] = field(default_factory=dict)


def _chunk_id(record: PassageRecord, strategy: ChunkStrategy, index: int) -> str:
    seed = f"{record.passage_id}:{strategy.value}:{index}".encode()
    return hashlib.blake2b(seed, digest_size=12).hexdigest()


def _build(record: PassageRecord, strategy: ChunkStrategy, texts: list[str], *, parent: bool = False) -> list[Chunk]:
    return [
        Chunk(
            chunk_id=_chunk_id(record, strategy, index),
            passage_id=record.passage_id,
            query_id=record.query_id,
            text=text.strip(),
            language=record.language,
            source_lang=record.source_lang,
            target_lang=record.target_lang,
            strategy=strategy,
            parent_text=record.text if parent else None,
            relevance=record.relevance,
            metadata={**record.metadata, "chunk_index": index},
        )
        for index, text in enumerate(texts)
        if text.strip()
    ]


def native_passage(record: PassageRecord) -> list[Chunk]:
    return _build(record, ChunkStrategy.NATIVE, [record.text])


def chunk_tokens(text: str) -> list[str]:
    """Tokenize without detaching Indic combining marks from their base letters."""
    values: list[str] = []
    current: list[str] = []
    for character in text:
        category = unicodedata.category(character)
        if category[0] in {"L", "N", "M"} or character == "_":
            current.append(character)
            continue
        if current:
            values.append("".join(current))
            current = []
        if not character.isspace():
            values.append(character)
    if current:
        values.append("".join(current))
    return values


def fixed_token_chunks(record: PassageRecord, size: int, overlap: int) -> list[Chunk]:
    tokens = chunk_tokens(record.text)
    step = max(1, size - overlap)
    texts = [" ".join(tokens[start : start + size]) for start in range(0, len(tokens), step)]
    strategy = {
        128: ChunkStrategy.FIXED_128,
        256: ChunkStrategy.FIXED_256,
        512: ChunkStrategy.FIXED_512,
    }[size]
    return _build(record, strategy, texts)


def sentence_window(record: PassageRecord, window: int = 1) -> list[Chunk]:
    sentences = [sentence.strip() for sentence in SENTENCE_RE.split(record.text) if sentence.strip()]
    if len(sentences) <= 1:
        return _build(record, ChunkStrategy.SENTENCE_WINDOW, [record.text])
    texts = [
        " ".join(sentences[max(0, index - window) : min(len(sentences), index + window + 1)])
        for index in range(len(sentences))
    ]
    return _build(record, ChunkStrategy.SENTENCE_WINDOW, texts)


def _word_set(text: str) -> set[str]:
    return set(content_tokens(text))


def semantic_chunks(record: PassageRecord, similarity_floor: float = 0.12) -> list[Chunk]:
    """Lightweight topic-boundary chunking; production can swap in sentence embeddings."""
    sentences = [sentence.strip() for sentence in SENTENCE_RE.split(record.text) if sentence.strip()]
    if len(sentences) <= 2:
        return _build(record, ChunkStrategy.SEMANTIC, [record.text])

    groups: list[list[str]] = [[sentences[0]]]
    for sentence in sentences[1:]:
        previous = _word_set(groups[-1][-1])
        current = _word_set(sentence)
        union = previous | current
        similarity = len(previous & current) / len(union) if union else 0
        if similarity < similarity_floor or len(groups[-1]) >= 4:
            groups.append([sentence])
        else:
            groups[-1].append(sentence)
    return _build(record, ChunkStrategy.SEMANTIC, [" ".join(group) for group in groups])


def parent_child_chunks(record: PassageRecord, child_size: int = 96, overlap: int = 24) -> list[Chunk]:
    tokens = chunk_tokens(record.text)
    step = child_size - overlap
    texts = [" ".join(tokens[start : start + child_size]) for start in range(0, len(tokens), step)]
    return _build(record, ChunkStrategy.PARENT_CHILD, texts, parent=True)


def chunk_record(record: PassageRecord, strategy: ChunkStrategy) -> list[Chunk]:
    if strategy in (ChunkStrategy.NATIVE, ChunkStrategy.HYBRID):
        return native_passage(record)
    if strategy is ChunkStrategy.FIXED_128:
        return fixed_token_chunks(record, 128, 24)
    if strategy is ChunkStrategy.FIXED_256:
        return fixed_token_chunks(record, 256, 48)
    if strategy is ChunkStrategy.FIXED_512:
        return fixed_token_chunks(record, 512, 96)
    if strategy is ChunkStrategy.SENTENCE_WINDOW:
        return sentence_window(record)
    if strategy is ChunkStrategy.SEMANTIC:
        return semantic_chunks(record)
    if strategy is ChunkStrategy.PARENT_CHILD:
        return parent_child_chunks(record)
    raise ValueError(f"Unsupported strategy: {strategy}")
