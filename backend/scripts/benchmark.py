"""Run real retrieval and pipeline benchmarks and atomically replace benchmarks/latest.json."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

from app.config import get_settings
from app.harness import RagHarness
from app.indexing import normalize_passage, passage_id
from app.models import ChunkStrategy, RagRequest
from app.msmarco import LANGUAGES, stream_msmarco
from app.retrieval import HybridRetriever

STRATEGIES = [
    ChunkStrategy.NATIVE,
    ChunkStrategy.FIXED_128,
    ChunkStrategy.FIXED_256,
    ChunkStrategy.FIXED_512,
    ChunkStrategy.SENTENCE_WINDOW,
    ChunkStrategy.SEMANTIC,
    ChunkStrategy.PARENT_CHILD,
    ChunkStrategy.HYBRID,
]


def percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("Cannot compute a percentile without samples")
    index = (len(ordered) - 1) * quantile
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - index) + ordered[upper] * (index - lower)


def metrics(retrieved: list[list[str]], relevant: list[set[str]]) -> dict[str, float]:
    recall5 = []
    recall10 = []
    reciprocal_ranks = []
    ndcgs = []
    for ranking, expected in zip(retrieved, relevant, strict=True):
        denominator = max(len(expected), 1)
        recall5.append(len(set(ranking[:5]) & expected) / denominator)
        recall10.append(len(set(ranking[:10]) & expected) / denominator)
        hit_rank = next((rank for rank, item in enumerate(ranking[:10], 1) if item in expected), None)
        reciprocal_ranks.append(1 / hit_rank if hit_rank else 0)
        dcg = sum((1 / math.log2(rank + 1)) for rank, item in enumerate(ranking[:10], 1) if item in expected)
        ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(len(expected), 10) + 1)) or 1
        ndcgs.append(dcg / ideal)
    return {
        "recall_at_5": statistics.fmean(recall5),
        "recall_at_10": statistics.fmean(recall10),
        "mrr_at_10": statistics.fmean(reciprocal_ranks),
        "ndcg_at_10": statistics.fmean(ndcgs),
    }


def load_queries(languages: list[str], count: int, schema_version: int) -> list[dict]:
    queries = []
    base, remainder = divmod(count, len(languages))
    for language_index, language in enumerate(languages):
        language_count = base + (1 if language_index < remainder else 0)
        dataset = stream_msmarco(language, "validation")
        for index, example in enumerate(dataset):
            if index >= language_count:
                break
            selected = example.get("passages", {}).get("is_selected", [])
            if schema_version >= 2:
                translated = example.get("passages", {}).get("Translated_passages", [])
                expected = {
                    passage_id(language, normalize_passage(translated[passage_index]))
                    for passage_index, label in enumerate(selected)
                    if int(label) > 0 and passage_index < len(translated)
                }
            else:
                expected = {
                    f"{language}:{int(example['query_id'])}:{passage_index}"
                    for passage_index, label in enumerate(selected)
                    if int(label) > 0
                }
            queries.append(
                {
                    "query": example["query"],
                    "query_id": int(example["query_id"]),
                    "language": language,
                    "relevant": expected,
                }
            )
    return queries


async def run(args: argparse.Namespace) -> dict:
    settings = get_settings()
    retriever = await asyncio.to_thread(HybridRetriever, settings)
    if retriever.backend not in {"qdrant_local", "qdrant_remote"}:
        raise RuntimeError("A real Qdrant collection and sparse.db are required for benchmarking")
    queries = await asyncio.to_thread(
        load_queries, args.languages, args.samples, retriever.schema_version
    )
    if not queries:
        raise RuntimeError("No labelled validation queries were loaded")

    strategy_rows = []
    for strategy in STRATEGIES:
        rankings: list[list[str]] = []
        relevant = []
        latencies = []
        for item in queries:
            started = time.perf_counter()
            sources, _ = await retriever.search(
                item["query"], strategy=strategy, language=item["language"], limit=10
            )
            latencies.append((time.perf_counter() - started) * 1000)
            if item["relevant"]:
                rankings.append([source.passage_id for source in sources])
                relevant.append(item["relevant"])
        strategy_rows.append(
            {
                "strategy": strategy.value,
                **metrics(rankings, relevant),
                "latency_ms": statistics.fmean(latencies),
            }
        )

    harness = RagHarness(settings, retriever)
    totals = []
    trace_fields = [
        "embedding",
        "dense_retrieval",
        "sparse_retrieval",
        "fusion",
        "generation",
        "grounding_check",
        "rag_total",
    ]
    breakdown: dict[str, list[float]] = {field: [] for field in trace_fields}
    for item in queries:
        response = await harness.run(
            RagRequest(query=item["query"], language=item["language"], strategy=ChunkStrategy.HYBRID)
        )
        totals.append(response.latency.total)
        for field in trace_fields:
            breakdown[field].append(getattr(response.latency, field))

    hybrid = next(row for row in strategy_rows if row["strategy"] == "hybrid")
    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "status": "complete",
        "sample_count": len(queries),
        "retrieval_quality_sample_count": sum(bool(item["relevant"]) for item in queries),
        "dataset": "ai4bharat/MSMARCO-XI",
        "languages": args.languages,
        "latency_ms": {
            "p50": percentile(totals, 0.5),
            "p70": percentile(totals, 0.7),
            "p100": max(totals),
            "average": statistics.fmean(totals),
            "min": min(totals),
            "max": max(totals),
        },
        "retrieval_quality": {
            key: hybrid[key]
            for key in ("recall_at_5", "recall_at_10", "mrr_at_10", "ndcg_at_10")
        },
        "pipeline_breakdown_ms": {
            "stt_finalize": None,
            **{field: statistics.fmean(values) for field, values in breakdown.items()},
        },
        "strategies": strategy_rows,
        "methodology": {
            "split": "validation",
            "index_schema_version": retriever.schema_version,
            "stt_included": False,
            "indexing_time_excluded": True,
            "notes": "Typed validation queries; STT finalize is null until a separate voice run is supplied.",
        },
    }
    retriever.close()
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--languages", nargs="+", choices=LANGUAGES, default=list(LANGUAGES))
    parser.add_argument("--samples", type=int, default=300)
    args = parser.parse_args()
    payload = asyncio.run(run(args))
    target = get_settings().benchmark_path
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=target.parent, delete=False) as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        temp_path = Path(handle.name)
    temp_path.replace(target)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
