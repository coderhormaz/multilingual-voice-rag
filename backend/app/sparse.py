from __future__ import annotations

import hashlib
import math
from collections import Counter

from .lexical import content_tokens


def token_index(token: str) -> int:
    """Map a Unicode token to a stable unsigned 32-bit sparse-vector index."""
    return int.from_bytes(
        hashlib.blake2s(token.encode("utf-8"), digest_size=4).digest(), "little"
    )


def sparse_values(text: str) -> tuple[list[int], list[float]]:
    """Create deterministic sublinear-TF values; Qdrant applies collection IDF."""
    counts: Counter[int] = Counter(token_index(token) for token in content_tokens(text))
    ordered = sorted(counts)
    return ordered, [1.0 + math.log(counts[index]) for index in ordered]
