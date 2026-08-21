import json
import sqlite3
import uuid

import pytest
from qdrant_client import QdrantClient, models

from app.config import Settings
from app.embedder import FeatureHashEmbedder
from app.harness import RagHarness
from app.models import ChunkStrategy, RagRequest
from app.retrieval import HybridRetriever
from app.sparse import sparse_values


@pytest.fixture
def indexed_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "app.retrieval.load_embedder",
        lambda *_: FeatureHashEmbedder(),
    )
    settings = Settings(
        root_dir=tmp_path,
        qdrant_url="",
        qdrant_path="backend/data/qdrant",
        sparse_db_path="backend/data/sparse.db",
        embedding_model="test/feature-hash",
        dense_score_threshold=0.03,
        low_evidence_threshold=0.4,
        generation_base_url="",
        generation_api_key="",
        generation_model="",
    )
    data_dir = tmp_path / "backend" / "data"
    data_dir.mkdir(parents=True)
    passages = [
        (
            "cat",
            "The Cat in the Hat was written by Dr. Seuss (Theodor Seuss Geisel).",
        ),
        (
            "manhattan",
            "The Manhattan Project began the atomic era and changed warfare.",
        ),
        (
            "plants",
            "Photosynthesis lets plants convert sunlight into chemical energy.",
        ),
    ]
    embedder = FeatureHashEmbedder()
    client = QdrantClient(path=str(settings.resolved_qdrant_path))
    client.create_collection(
        collection_name=settings.qdrant_collection,
        vectors_config=models.VectorParams(size=embedder.dimension, distance=models.Distance.COSINE),
    )
    client.upsert(
        settings.qdrant_collection,
        points=[
            models.PointStruct(
                id=index,
                vector=embedder.encode_documents([text])[0],
                payload={
                    "chunk_id": key,
                    "passage_id": f"test:{key}",
                    "query_id": index,
                    "text": text,
                    "language": "en",
                    "source_lang": "eng_Latn",
                    "target_lang": "eng_Latn",
                    "chunking_strategy": "native",
                    "parent_text": None,
                    "relevance": None,
                    "metadata": {"dataset": "test"},
                },
            )
            for index, (key, text) in enumerate(passages, start=1)
        ],
    )
    client.close()

    connection = sqlite3.connect(settings.resolved_sparse_db_path)
    connection.execute(
        """
        CREATE VIRTUAL TABLE chunks_fts USING fts5(
            chunk_id UNINDEXED, passage_id UNINDEXED, query_id UNINDEXED, text,
            language UNINDEXED, source_lang UNINDEXED, target_lang UNINDEXED,
            strategy UNINDEXED, parent_text UNINDEXED, relevance UNINDEXED,
            metadata UNINDEXED, tokenize='unicode61'
        )
        """
    )
    connection.executemany(
        "INSERT INTO chunks_fts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                key,
                f"test:{key}",
                index,
                text,
                "en",
                "eng_Latn",
                "eng_Latn",
                "native",
                None,
                None,
                '{"dataset":"test"}',
            )
            for index, (key, text) in enumerate(passages, start=1)
        ],
    )
    connection.commit()
    connection.close()
    (data_dir / "index_manifest.json").write_text(
        json.dumps({"embedding_model": settings.embedding_model}),
        encoding="utf-8",
    )
    return settings


@pytest.fixture
def indexed_v2_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "app.retrieval.load_embedder",
        lambda *_: FeatureHashEmbedder(),
    )
    settings = Settings(
        root_dir=tmp_path,
        qdrant_url="",
        qdrant_path="backend/data/qdrant-v2",
        embedding_model="test/feature-hash",
        dense_score_threshold=0.03,
        low_evidence_threshold=0.4,
        generation_base_url="",
        generation_api_key="",
        generation_model="",
    )
    data_dir = tmp_path / "backend" / "data"
    data_dir.mkdir(parents=True)
    collection = "signal-v2-test"
    passages = [
        (
            "cat",
            "The Cat in the Hat was written by Dr. Seuss (Theodor Seuss Geisel).",
        ),
        (
            "manhattan",
            "The Manhattan Project began the atomic era and changed warfare.",
        ),
        (
            "plants",
            "Photosynthesis lets plants convert sunlight into chemical energy.",
        ),
    ]
    embedder = FeatureHashEmbedder()
    client = QdrantClient(path=str(settings.resolved_qdrant_path))
    client.create_collection(
        collection_name=collection,
        vectors_config={
            "dense": models.VectorParams(
                size=embedder.dimension,
                distance=models.Distance.COSINE,
            )
        },
        sparse_vectors_config={
            "lexical": models.SparseVectorParams(modifier=models.Modifier.IDF)
        },
    )
    points = []
    for key, text in passages:
        indices, values = sparse_values(text)
        point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"test:{key}"))
        points.append(
            models.PointStruct(
                id=point_id,
                vector={
                    "dense": embedder.encode_documents([text])[0],
                    "lexical": models.SparseVector(indices=indices, values=values),
                },
                payload={
                    "chunk_id": key,
                    "passage_id": f"test:{key}",
                    "text": text,
                    "language": "en",
                    "source_lang": "eng_Latn",
                    "target_lang": "eng_Latn",
                    "strategies": ["native", "fixed_128", "fixed_256"],
                    "parent_text": None,
                    "split": "test",
                },
            )
        )
    client.upsert(collection, points=points)
    client.close()
    (data_dir / "index_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "embedding_model": settings.embedding_model,
                "collection": collection,
            }
        ),
        encoding="utf-8",
    )
    return settings


@pytest.mark.asyncio
async def test_hybrid_returns_relevant_source(indexed_settings):
    retriever = HybridRetriever(indexed_settings)
    try:
        sources, trace = await retriever.search(
            "Who wrote The Cat in the Hat?",
            strategy=ChunkStrategy.HYBRID,
            language="en",
            limit=5,
        )
    finally:
        retriever.close()

    assert sources[0].passage_id == "test:cat"
    assert trace.embedding >= 0
    assert trace.fusion >= 0


@pytest.mark.asyncio
async def test_unrelated_query_can_abstain(indexed_settings):
    retriever = HybridRetriever(indexed_settings)
    try:
        sources, _ = await retriever.search("zxqv noncorpus token", language="en", limit=5)
    finally:
        retriever.close()
    assert not sources


@pytest.mark.asyncio
async def test_stop_words_do_not_retrieve_an_unrelated_passage(indexed_settings):
    retriever = HybridRetriever(indexed_settings)
    try:
        sources, _ = await retriever.search("Who wrote Hamlet?", language="en", limit=5)
    finally:
        retriever.close()
    assert not sources


@pytest.mark.asyncio
async def test_harness_answers_from_retrieved_evidence(indexed_settings):
    retriever = HybridRetriever(indexed_settings)
    try:
        result = await RagHarness(indexed_settings, retriever).run(
            RagRequest(query="Who wrote The Cat in the Hat?")
        )
    finally:
        retriever.close()

    assert result.answer == "The Cat in the Hat was written by Dr. Seuss (Theodor Seuss Geisel)."
    assert result.grounded is True
    assert result.sources[0].passage_id == "test:cat"


@pytest.mark.asyncio
async def test_schema_v2_server_side_hybrid_returns_relevant_source(indexed_v2_settings):
    retriever = HybridRetriever(indexed_v2_settings)
    try:
        sources, trace = await retriever.search(
            "Who wrote The Cat in the Hat?",
            strategy=ChunkStrategy.HYBRID,
            language="en",
            limit=3,
        )
    finally:
        retriever.close()

    assert retriever.schema_version == 2
    assert sources[0].passage_id == "test:cat"
    assert sources[0].dense_rank is not None
    assert sources[0].sparse_rank is not None
    assert trace.dense_retrieval >= 0
    assert trace.sparse_retrieval == 0


@pytest.mark.asyncio
async def test_voice_latency_is_last_audio_frame_plus_rag(indexed_settings):
    retriever = HybridRetriever(indexed_settings)
    try:
        result = await RagHarness(indexed_settings, retriever).run(
            RagRequest(
                query="Who wrote The Cat in the Hat?",
                stt_finalize_ms=37.5,
            )
        )
    finally:
        retriever.close()

    assert result.latency.stt_finalize == 37.5
    assert result.latency.rag_total > 0
    assert result.latency.total == pytest.approx(result.latency.rag_total + 37.5)
