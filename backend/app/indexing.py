from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass

from .chunking import PassageRecord, chunk_record
from .models import ChunkStrategy

INDEX_STRATEGIES = (
    ChunkStrategy.NATIVE,
    ChunkStrategy.FIXED_128,
    ChunkStrategy.FIXED_256,
    ChunkStrategy.FIXED_512,
    ChunkStrategy.SENTENCE_WINDOW,
    ChunkStrategy.SEMANTIC,
    ChunkStrategy.PARENT_CHILD,
)


def normalize_passage(text: str) -> str:
    return " ".join(text.split())


def passage_id(language: str, text: str) -> str:
    normalized = normalize_passage(text).casefold()
    digest = hashlib.blake2b(normalized.encode("utf-8"), digest_size=16).hexdigest()
    return f"{language}:{digest}"


@dataclass(slots=True)
class IndexChunk:
    point_id: str
    chunk_id: str
    passage_id: str
    text: str
    language: str
    source_lang: str
    target_lang: str
    strategies: tuple[str, ...]
    parent_text: str | None
    split: str


def merged_chunks(record: PassageRecord) -> list[IndexChunk]:
    """Keep every strategy while embedding identical representations only once."""
    merged: dict[tuple[str, str | None], set[str]] = {}
    for strategy in INDEX_STRATEGIES:
        for chunk in chunk_record(record, strategy):
            text = normalize_passage(chunk.text)
            parent = normalize_passage(chunk.parent_text) if chunk.parent_text else None
            merged.setdefault((text, parent), set()).add(strategy.value)

    values: list[IndexChunk] = []
    for (text, parent), strategies in sorted(
        merged.items(), key=lambda item: (item[0][0], item[0][1] or "")
    ):
        seed = f"{record.passage_id}\0{text}\0{parent or ''}"
        chunk_digest = hashlib.blake2b(seed.encode("utf-8"), digest_size=16).hexdigest()
        values.append(
            IndexChunk(
                point_id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"signal-v2:{chunk_digest}")),
                chunk_id=chunk_digest,
                passage_id=record.passage_id,
                text=text,
                language=record.language,
                source_lang=record.source_lang,
                target_lang=record.target_lang,
                strategies=tuple(sorted(strategies)),
                parent_text=parent,
                split=str(record.metadata.get("split", "unknown")),
            )
        )
    return values
