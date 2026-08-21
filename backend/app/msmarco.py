from __future__ import annotations

from typing import Any

LANGUAGE_FILE_PREFIXES = {
    "as": "asm",
    "bn": "ben",
    "gu": "guj",
    "hi": "hin",
    "kn": "kan",
    "ml": "mal",
    "mr": "mar",
    "ne": "nep",
    "or": "ori",
    "pa": "pan",
    "sa": "san",
    "ta": "tam",
    "te": "tel",
    "ur": "urd",
}
LANGUAGES = tuple(LANGUAGE_FILE_PREFIXES)


def msmarco_parquet_url(language: str, split: str) -> str:
    if language not in LANGUAGE_FILE_PREFIXES:
        raise ValueError(f"Unsupported MSMARCO-XI language: {language}")
    if split not in {"train", "validation"}:
        raise ValueError(f"Unsupported MSMARCO-XI split: {split}")
    prefix = LANGUAGE_FILE_PREFIXES[language]
    suffix = "train" if split == "train" else "val"
    return (
        "hf://datasets/ai4bharat/MSMARCO-XI/"
        f"{split}/{prefix}{suffix}.parquet"
    )


def stream_msmarco(language: str, split: str) -> Any:
    """Stream one language shard despite the repository's stale builder configs."""
    from datasets import load_dataset

    return load_dataset(
        "parquet",
        data_files={split: msmarco_parquet_url(language, split)},
        split=split,
        streaming=True,
    )
