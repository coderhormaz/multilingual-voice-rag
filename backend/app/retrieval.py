from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from pathlib import Path
from typing import Any

from .chunking import Chunk
from .config import Settings
from .embedder import load_embedder
from .lexical import content_tokens, lexical_coverage
from .models import ChunkStrategy, LatencyTrace, Source
from .sparse import sparse_values
from .vector_store import qdrant_client


class SQLiteSparseIndex:
    """Persistent FTS5/BM25 index built alongside the Qdrant collection."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def search(
        self,
        query: str,
        limit: int,
        language: str | None = None,
        strategy: ChunkStrategy = ChunkStrategy.NATIVE,
    ) -> list[tuple[Chunk, float]]:
        terms = content_tokens(query)
        if not terms:
            return []
        match_query = " OR ".join(f'"{term.replace(chr(34), chr(34) * 2)}"' for term in terms)
        connection = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)
        connection.row_factory = sqlite3.Row
        try:
            rows = connection.execute(
                """
                SELECT chunk_id, passage_id, query_id, text, language, source_lang, target_lang,
                       strategy, parent_text, relevance, metadata, bm25(chunks_fts) AS rank
                FROM chunks_fts
                WHERE chunks_fts MATCH ?
                  AND (? IS NULL OR language = ?)
                  AND strategy = ?
                ORDER BY rank
                LIMIT ?
                """,
                (match_query, language, language, strategy.value, limit),
            ).fetchall()
        finally:
            connection.close()
        return [
            (
                Chunk(
                    chunk_id=row["chunk_id"],
                    passage_id=row["passage_id"],
                    query_id=row["query_id"],
                    text=row["text"],
                    language=row["language"],
                    source_lang=row["source_lang"],
                    target_lang=row["target_lang"],
                    strategy=ChunkStrategy(row["strategy"]),
                    parent_text=row["parent_text"],
                    relevance=row["relevance"],
                    metadata=json.loads(row["metadata"] or "{}"),
                ),
                max(0.0, -float(row["rank"])),
            )
            for row in rows
        ]


class HybridRetriever:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        sparse_path = settings.resolved_sparse_db_path
        manifest_path = settings.root_dir / "backend" / "data" / "index_manifest.json"
        if not manifest_path.exists():
            raise RuntimeError(f"Index manifest does not exist at {manifest_path}")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self._schema_version = int(manifest.get("schema_version", 1))
        if self._schema_version < 2 and not sparse_path.exists():
            raise RuntimeError(f"Sparse index does not exist at {sparse_path}")
        indexed_model = manifest.get("embedding_model")
        if indexed_model != settings.embedding_model:
            raise RuntimeError(
                f"Index uses {indexed_model!r}, but EMBEDDING_MODEL is {settings.embedding_model!r}"
            )

        if self._schema_version >= 2:
            self._collection = str(manifest["collection"])
            self._collections = {}
        else:
            configured_collections = manifest.get("collections") or {
                strategy.value: settings.qdrant_collection
                for strategy in ChunkStrategy
                if strategy is not ChunkStrategy.HYBRID
            }
            self._collections = {
                ChunkStrategy(strategy): name for strategy, name in configured_collections.items()
            }
            self._collection = ""
        self._qdrant, self.backend = qdrant_client(settings)
        expected = (
            {self._collection}
            if self._schema_version >= 2
            else set(self._collections.values())
        )
        missing = sorted(name for name in expected if not self._qdrant.collection_exists(name))
        if missing:
            self._qdrant.close()
            raise RuntimeError(f"Qdrant collections have not been indexed: {', '.join(missing)}")
        try:
            self.embedder = load_embedder(
                settings.embedding_model,
                settings.embedding_onnx_file,
            )
        except Exception:
            self._qdrant.close()
            raise
        self._sqlite_sparse = SQLiteSparseIndex(sparse_path) if self._schema_version < 2 else None

    @property
    def real_embeddings(self) -> bool:
        return bool(self.embedder.is_real_model)

    @property
    def schema_version(self) -> int:
        return self._schema_version

    def close(self) -> None:
        self._qdrant.close()

    async def _dense_search(
        self, query: str, strategy: ChunkStrategy, limit: int, language: str | None
    ) -> tuple[list[tuple[Chunk, float]], float, float]:
        from qdrant_client import models

        embed_start = time.perf_counter()
        query_vector = (await asyncio.to_thread(self.embedder.encode_queries, [query]))[0]
        embedding_ms = (time.perf_counter() - embed_start) * 1000
        concrete = ChunkStrategy.NATIVE if strategy is ChunkStrategy.HYBRID else strategy
        conditions = []
        if language and language not in {"unknown", "auto"}:
            conditions.append(
                models.FieldCondition(key="language", match=models.MatchValue(value=language))
            )

        retrieval_start = time.perf_counter()
        response = await asyncio.to_thread(
            self._qdrant.query_points,
            collection_name=self._collections[concrete],
            query=query_vector,
            query_filter=models.Filter(must=conditions),
            limit=limit,
            with_payload=True,
            score_threshold=self.settings.dense_score_threshold,
        )
        results: list[tuple[Chunk, float]] = []
        for point in response.points:
            payload = point.payload or {}
            payload_strategy = payload.get("chunking_strategy", "native")
            results.append(
                (
                    Chunk(
                        chunk_id=str(payload.get("chunk_id", point.id)),
                        passage_id=str(payload.get("passage_id", point.id)),
                        query_id=payload.get("query_id"),
                        text=str(payload.get("text", "")),
                        language=str(payload.get("language", "unknown")),
                        source_lang=str(payload.get("source_lang", "eng_Latn")),
                        target_lang=str(payload.get("target_lang", "")),
                        strategy=ChunkStrategy(payload_strategy),
                        parent_text=payload.get("parent_text"),
                        relevance=payload.get("relevance"),
                        metadata=payload.get("metadata", {}),
                    ),
                    max(0.0, float(point.score)),
                )
            )
        dense_ms = (time.perf_counter() - retrieval_start) * 1000
        return results, embedding_ms, dense_ms

    async def search(
        self,
        query: str,
        *,
        strategy: ChunkStrategy = ChunkStrategy.HYBRID,
        language: str | None = None,
        limit: int = 5,
    ) -> tuple[list[Source], LatencyTrace]:
        if self._schema_version >= 2:
            return await self._search_v2(query, strategy=strategy, language=language, limit=limit)
        concrete = ChunkStrategy.NATIVE if strategy is ChunkStrategy.HYBRID else strategy

        async def sparse_search() -> tuple[list[tuple[Chunk, float]], float]:
            sparse_start = time.perf_counter()
            values = await asyncio.to_thread(
                self._sqlite_sparse.search,  # type: ignore[union-attr]
                query,
                limit * 4,
                language,
                concrete,
            )
            return values, (time.perf_counter() - sparse_start) * 1000

        dense, sparse = await asyncio.gather(
            self._dense_search(query, strategy, limit * 4, language),
            sparse_search(),
        )
        dense_results, embedding_ms, dense_ms = dense
        sparse_results, sparse_ms = sparse

        fusion_start = time.perf_counter()
        fused: dict[str, dict[str, Any]] = {}
        for rank, (chunk, score) in enumerate(dense_results, start=1):
            fused.setdefault(chunk.chunk_id, {"chunk": chunk, "rrf": 0.0})
            fused[chunk.chunk_id].update(dense_rank=rank, dense_score=score)
            fused[chunk.chunk_id]["rrf"] += 1 / (60 + rank)
        for rank, (chunk, score) in enumerate(sparse_results, start=1):
            fused.setdefault(chunk.chunk_id, {"chunk": chunk, "rrf": 0.0})
            fused[chunk.chunk_id].update(sparse_rank=rank, sparse_score=score)
            fused[chunk.chunk_id]["rrf"] += 1 / (60 + rank)

        ordered = sorted(fused.values(), key=lambda item: item["rrf"], reverse=True)[:limit]
        max_rrf = 2 / 61

        def calibrated_score(item: dict[str, Any]) -> float:
            dense_score = item.get("dense_score")
            dense_strength = 0.0
            if dense_score is not None:
                floor = self.settings.dense_score_threshold
                dense_strength = max(0.0, min(1.0, (dense_score - floor) / max(1 - floor, 1e-9)))
            lexical_strength = lexical_coverage(query, item["chunk"].text)
            strength = max(dense_strength, lexical_strength)
            if "dense_rank" in item and "sparse_rank" in item:
                strength += (1.0 - strength) * 0.1
            rrf_strength = min(1.0, item["rrf"] / max_rrf)
            return min(1.0, strength * (0.8 + 0.2 * rrf_strength))

        sources = [
            Source(
                passage=item["chunk"].parent_text or item["chunk"].text,
                parent_passage=item["chunk"].parent_text,
                language=item["chunk"].language,
                retrieval_score=calibrated_score(item),
                chunking_strategy=(
                    ChunkStrategy.HYBRID.value
                    if strategy is ChunkStrategy.HYBRID
                    else item["chunk"].strategy.value
                ),
                passage_id=item["chunk"].passage_id,
                query_id=item["chunk"].query_id,
                source_lang=item["chunk"].source_lang,
                target_lang=item["chunk"].target_lang,
                dense_rank=item.get("dense_rank"),
                sparse_rank=item.get("sparse_rank"),
                relevance=item["chunk"].relevance,
            )
            for item in ordered
        ]
        fusion_ms = (time.perf_counter() - fusion_start) * 1000
        return sources, LatencyTrace(
            embedding=embedding_ms,
            dense_retrieval=dense_ms,
            sparse_retrieval=sparse_ms,
            fusion=fusion_ms,
        )

    async def _search_v2(
        self,
        query: str,
        *,
        strategy: ChunkStrategy,
        language: str | None,
        limit: int,
    ) -> tuple[list[Source], LatencyTrace]:
        from qdrant_client import models

        embed_start = time.perf_counter()
        query_vector = (await asyncio.to_thread(self.embedder.encode_queries, [query]))[0]
        embedding_ms = (time.perf_counter() - embed_start) * 1000
        indices, values = sparse_values(query)
        sparse_query = models.SparseVector(indices=indices, values=values)

        conditions = []
        if language and language not in {"unknown", "auto"}:
            conditions.append(
                models.FieldCondition(key="language", match=models.MatchValue(value=language))
            )
        if strategy is not ChunkStrategy.HYBRID:
            conditions.append(
                models.FieldCondition(
                    key="strategies", match=models.MatchValue(value=strategy.value)
                )
            )
        query_filter = models.Filter(must=conditions) if conditions else None
        candidate_limit = max(20, limit * 4)
        search_params = models.SearchParams(hnsw_ef=128, exact=False)
        payload_fields = [
            "chunk_id",
            "passage_id",
            "text",
            "language",
            "source_lang",
            "target_lang",
            "strategies",
            "parent_text",
            "split",
        ]
        hybrid = models.QueryRequest(
            prefetch=[
                models.Prefetch(
                    query=query_vector,
                    using="dense",
                    filter=query_filter,
                    params=search_params,
                    score_threshold=self.settings.dense_score_threshold,
                    limit=candidate_limit,
                ),
                models.Prefetch(
                    query=sparse_query,
                    using="lexical",
                    filter=query_filter,
                    limit=candidate_limit,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            filter=query_filter,
            limit=candidate_limit,
            with_payload=payload_fields,
        )
        dense_request = models.QueryRequest(
            query=query_vector,
            using="dense",
            filter=query_filter,
            params=search_params,
            score_threshold=self.settings.dense_score_threshold,
            limit=candidate_limit,
            with_payload=False,
        )
        sparse_request = models.QueryRequest(
            query=sparse_query,
            using="lexical",
            filter=query_filter,
            limit=candidate_limit,
            with_payload=False,
        )
        retrieval_start = time.perf_counter()
        responses = await asyncio.to_thread(
            self._qdrant.query_batch_points,
            collection_name=self._collection,
            requests=[hybrid, dense_request, sparse_request],
        )
        retrieval_ms = (time.perf_counter() - retrieval_start) * 1000
        dense_points = responses[1].points
        sparse_points = responses[2].points
        dense_by_id = {
            str(point.id): (rank, max(0.0, float(point.score)))
            for rank, point in enumerate(dense_points, start=1)
        }
        sparse_by_id = {
            str(point.id): rank for rank, point in enumerate(sparse_points, start=1)
        }

        sources: list[Source] = []
        seen_passages: set[str] = set()
        for point in responses[0].points:
            payload = point.payload or {}
            source_passage_id = str(payload.get("passage_id", point.id))
            if source_passage_id in seen_passages:
                continue
            seen_passages.add(source_passage_id)
            dense_rank, dense_score = dense_by_id.get(str(point.id), (None, None))
            passage = str(payload.get("parent_text") or payload.get("text", ""))
            floor = self.settings.dense_score_threshold
            dense_strength = (
                max(0.0, min(1.0, (dense_score - floor) / max(1 - floor, 1e-9)))
                if dense_score is not None
                else 0.0
            )
            lexical_strength = lexical_coverage(query, passage)
            confidence = max(dense_strength, lexical_strength)
            if dense_rank is not None and str(point.id) in sparse_by_id:
                confidence += (1.0 - confidence) * 0.1
            sources.append(
                Source(
                    passage=passage,
                    parent_passage=payload.get("parent_text"),
                    language=str(payload.get("language", "unknown")),
                    retrieval_score=min(1.0, confidence),
                    chunking_strategy=(
                        ChunkStrategy.HYBRID.value
                        if strategy is ChunkStrategy.HYBRID
                        else strategy.value
                    ),
                    passage_id=source_passage_id,
                    query_id=None,
                    source_lang=str(payload.get("source_lang", "eng_Latn")),
                    target_lang=str(payload.get("target_lang", "")),
                    dense_rank=dense_rank,
                    sparse_rank=sparse_by_id.get(str(point.id)),
                    relevance=None,
                )
            )
            if len(sources) >= limit:
                break
        return sources, LatencyTrace(
            embedding=embedding_ms,
            dense_retrieval=retrieval_ms,
            sparse_retrieval=0,
            fusion=0,
        )
