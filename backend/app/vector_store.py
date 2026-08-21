from __future__ import annotations

from typing import Any

from .config import Settings


def qdrant_client(settings: Settings, *, create_local_path: bool = False) -> tuple[Any, str]:
    from qdrant_client import QdrantClient

    if settings.qdrant_url:
        return (
            QdrantClient(
                url=settings.qdrant_url,
                api_key=settings.qdrant_api_key or None,
                timeout=5,
                prefer_grpc=settings.qdrant_prefer_grpc,
            ),
            "qdrant_remote",
        )

    path = settings.resolved_qdrant_path
    if not create_local_path and not path.exists():
        raise RuntimeError(f"Qdrant index does not exist at {path}")
    path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(path)), "qdrant_local"
