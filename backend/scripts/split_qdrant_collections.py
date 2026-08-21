"""One-time migration from a mixed collection to per-strategy Qdrant collections."""

from __future__ import annotations

import json

from qdrant_client import models

from app.config import get_settings
from app.models import ChunkStrategy
from app.vector_store import qdrant_client

STRATEGIES = [strategy for strategy in ChunkStrategy if strategy is not ChunkStrategy.HYBRID]


def main() -> None:
    settings = get_settings()
    client, _ = qdrant_client(settings)
    source = settings.qdrant_collection
    if not client.collection_exists(source):
        raise SystemExit(f"Source collection {source!r} does not exist")
    source_count = client.count(source, exact=True).count
    vector_size = client.get_collection(source).config.params.vectors.size

    collections = {strategy: f"{source}-{strategy.value}" for strategy in STRATEGIES}
    for collection in collections.values():
        if client.collection_exists(collection):
            client.delete_collection(collection)
        client.create_collection(
            collection_name=collection,
            vectors_config=models.VectorParams(size=vector_size, distance=models.Distance.COSINE),
        )

    migrated = 0
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=source,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=True,
        )
        grouped: dict[ChunkStrategy, list[models.PointStruct]] = {
            strategy: [] for strategy in STRATEGIES
        }
        for point in points:
            strategy = ChunkStrategy((point.payload or {}).get("chunking_strategy", "native"))
            grouped[strategy].append(
                models.PointStruct(id=point.id, vector=point.vector, payload=point.payload)
            )
        for strategy, values in grouped.items():
            if values:
                client.upsert(collections[strategy], points=values, wait=True)
                migrated += len(values)
        print(f"migrated vectors: {migrated}", flush=True)
        if offset is None:
            break

    manifest_path = settings.root_dir / "backend" / "data" / "index_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.pop("collection", None)
    manifest["collections"] = {
        strategy.value: collection for strategy, collection in collections.items()
    }
    destination_count = sum(
        client.count(collection, exact=True).count for collection in collections.values()
    )
    if migrated != source_count or destination_count != source_count:
        client.close()
        raise RuntimeError(
            f"Migration verification failed: source={source_count}, "
            f"migrated={migrated}, destinations={destination_count}"
        )
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    client.delete_collection(source)
    client.close()
    print(json.dumps(manifest["collections"], indent=2))


if __name__ == "__main__":
    main()
