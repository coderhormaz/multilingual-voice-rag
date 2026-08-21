"""Build the schema-v2 deduplicated dense+sparse MSMARCO-XI Qdrant index."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterable
from datetime import UTC, datetime

from qdrant_client import models

from app.chunking import PassageRecord
from app.config import get_settings
from app.embedder import load_embedder
from app.indexing import INDEX_STRATEGIES, merged_chunks, normalize_passage, passage_id
from app.msmarco import LANGUAGES, stream_msmarco
from app.sparse import sparse_values
from app.vector_store import qdrant_client


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--languages", nargs="+", choices=LANGUAGES, default=list(LANGUAGES))
    parser.add_argument("--train-examples-per-language", type=int, default=400)
    parser.add_argument("--validation-queries", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--collection", default="")
    parser.add_argument("--recreate", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument(
        "--allow-local",
        action="store_true",
        help="Permit a local schema-v2 build for development; final runs should use Qdrant Cloud.",
    )
    return parser.parse_args()


def validation_allocations(languages: list[str], total: int) -> dict[str, int]:
    base, remainder = divmod(total, len(languages))
    return {
        language: base + (1 if index < remainder else 0)
        for index, language in enumerate(languages)
    }


def records_from_example(example: dict, language: str, split: str) -> Iterable[PassageRecord]:
    passages = example.get("passages", {})
    source_lang = example.get("source_lang", "eng_Latn")
    target_lang = example.get("target_lang", "")
    for text in passages.get("Translated_passages", []):
        normalized = normalize_passage(text or "")
        if normalized:
            yield PassageRecord(
                passage_id=passage_id(language, normalized),
                query_id=None,
                text=normalized,
                language=language,
                source_lang=source_lang,
                target_lang=target_lang,
                metadata={"dataset": "ai4bharat/MSMARCO-XI", "split": split},
            )
    for text in passages.get("English_passages", []):
        normalized = normalize_passage(text or "")
        if normalized:
            yield PassageRecord(
                passage_id=passage_id("en", normalized),
                query_id=None,
                text=normalized,
                language="en",
                source_lang="eng_Latn",
                target_lang="eng_Latn",
                metadata={"dataset": "ai4bharat/MSMARCO-XI", "split": split},
            )


def selected_examples(
    languages: list[str], train_limit: int, validation_total: int
) -> Iterable[tuple[str, str, dict]]:
    allocations = validation_allocations(languages, validation_total)
    for language in languages:
        # The live repository currently has no Telugu train Parquet shard.
        training_split = "validation" if language == "te" else "train"
        dataset = stream_msmarco(language, training_split)
        for index, example in enumerate(dataset):
            if index >= train_limit:
                break
            yield language, training_split, example

        validation = stream_msmarco(language, "validation")
        for index, example in enumerate(validation):
            if index >= allocations[language]:
                break
            yield language, "validation", example


def preflight(languages: list[str], train_limit: int, validation_total: int) -> dict[str, int]:
    passage_ids: set[str] = set()
    point_ids: set[str] = set()
    example_count = 0
    for language, split, example in selected_examples(languages, train_limit, validation_total):
        example_count += 1
        for record in records_from_example(example, language, split):
            if record.passage_id in passage_ids:
                continue
            passage_ids.add(record.passage_id)
            point_ids.update(chunk.point_id for chunk in merged_chunks(record))
    return {"examples": example_count, "passages": len(passage_ids), "points": len(point_ids)}


def fit_to_cap(args: argparse.Namespace, point_cap: int) -> tuple[int, dict[str, int]]:
    limit = args.train_examples_per_language
    stats = preflight(args.languages, limit, args.validation_queries)
    if stats["points"] <= point_cap:
        return limit, stats
    scaled = max(1, math.floor(limit * point_cap / stats["points"] * 0.98))
    stats = preflight(args.languages, scaled, args.validation_queries)
    if stats["points"] > point_cap:
        raise RuntimeError(
            f"Balanced preflight produced {stats['points']:,} points above cap {point_cap:,}; "
            "reduce --train-examples-per-language."
        )
    return scaled, stats


def create_collection(client, name: str, dimension: int, recreate: bool, remote: bool) -> None:
    if recreate and client.collection_exists(name):
        client.delete_collection(name)
    if client.collection_exists(name):
        return
    client.create_collection(
        collection_name=name,
        vectors_config={
            "dense": models.VectorParams(
                size=dimension,
                distance=models.Distance.COSINE,
                on_disk=True,
            )
        },
        sparse_vectors_config={
            "lexical": models.SparseVectorParams(
                index=models.SparseIndexParams(on_disk=True),
                modifier=models.Modifier.IDF,
            )
        },
        on_disk_payload=True,
        hnsw_config=models.HnswConfigDiff(m=16, ef_construct=128, on_disk=True),
        optimizers_config=models.OptimizersConfigDiff(indexing_threshold=20_000),
    )
    if remote:
        for field in ("language", "strategies", "passage_id", "split"):
            client.create_payload_index(
                collection_name=name,
                field_name=field,
                field_schema=models.PayloadSchemaType.KEYWORD,
                wait=True,
            )


def main() -> None:
    args = parse_args()
    settings = get_settings()
    actual_limit, stats = fit_to_cap(args, settings.qdrant_point_cap)
    preflight_payload = {
        "requested_train_examples_per_language": args.train_examples_per_language,
        "actual_train_examples_per_language": actual_limit,
        "validation_queries": args.validation_queries,
        "point_cap": settings.qdrant_point_cap,
        **stats,
    }
    print(json.dumps({"preflight": preflight_payload}, indent=2), flush=True)
    if args.preflight_only:
        return
    if not settings.qdrant_url and not args.allow_local:
        raise RuntimeError(
            "QDRANT_URL and QDRANT_API_KEY are required for the final Cloud index. "
            "Use --allow-local only for development."
        )

    embedder = load_embedder(settings.embedding_model, settings.embedding_onnx_file)
    client, backend = qdrant_client(settings, create_local_path=args.allow_local)
    collection = args.collection or f"{settings.qdrant_collection}-v2"
    create_collection(client, collection, embedder.dimension, args.recreate, bool(settings.qdrant_url))

    seen_passages: set[str] = set()
    batch = []
    indexed_points = 0
    indexed_examples = 0

    def flush() -> None:
        nonlocal indexed_points
        if not batch:
            return
        texts = [chunk.text for chunk in batch]
        vectors = embedder.encode_documents(texts)
        points = []
        for chunk, vector in zip(batch, vectors, strict=True):
            indices, values = sparse_values(chunk.text)
            points.append(
                models.PointStruct(
                    id=chunk.point_id,
                    vector={
                        "dense": vector,
                        "lexical": models.SparseVector(indices=indices, values=values),
                    },
                    payload={
                        "chunk_id": chunk.chunk_id,
                        "passage_id": chunk.passage_id,
                        "text": chunk.text,
                        "language": chunk.language,
                        "source_lang": chunk.source_lang,
                        "target_lang": chunk.target_lang,
                        "strategies": list(chunk.strategies),
                        "parent_text": chunk.parent_text,
                        "split": chunk.split,
                    },
                )
            )
        client.upsert(collection, points=points, wait=True)
        indexed_points += len(points)
        print(f"indexed unique points: {indexed_points:,}", flush=True)
        batch.clear()

    for language, split, example in selected_examples(
        args.languages, actual_limit, args.validation_queries
    ):
        indexed_examples += 1
        for record in records_from_example(example, language, split):
            if record.passage_id in seen_passages:
                continue
            seen_passages.add(record.passage_id)
            batch.extend(merged_chunks(record))
            if len(batch) >= args.batch_size:
                flush()
    flush()
    info = client.get_collection(collection)
    if info.points_count != stats["points"]:
        raise RuntimeError(
            f"Qdrant count verification failed: expected {stats['points']}, got {info.points_count}"
        )
    client.close()

    manifest = {
        "schema_version": 2,
        "generated_at": datetime.now(UTC).isoformat(),
        "dataset": "ai4bharat/MSMARCO-XI",
        "languages": args.languages,
        "train_examples_per_language": actual_limit,
        "validation_queries_indexed": args.validation_queries,
        "examples": indexed_examples,
        "unique_passages": len(seen_passages),
        "chunks": indexed_points,
        "point_cap": settings.qdrant_point_cap,
        "strategies": [strategy.value for strategy in INDEX_STRATEGIES],
        "embedding_model": settings.embedding_model,
        "embedding_onnx_file": settings.embedding_onnx_file,
        "collection": collection,
        "vector_backend": backend,
        "dense_vector": "dense",
        "sparse_vector": "lexical",
        "telugu_train_fallback": "validation",
    }
    target = settings.root_dir / "backend" / "data" / "index_manifest.json"
    target.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
