from app.chunking import PassageRecord, chunk_record, chunk_tokens
from app.models import ChunkStrategy


def record() -> PassageRecord:
    sentence = "Plants use sunlight to make glucose. Chlorophyll captures light energy. "
    return PassageRecord(
        passage_id="test:1:0",
        query_id=1,
        text=sentence * 120,
        language="en",
    )


def test_multiple_strategies_produce_distinct_metadata():
    strategies = [
        ChunkStrategy.NATIVE,
        ChunkStrategy.FIXED_128,
        ChunkStrategy.FIXED_256,
        ChunkStrategy.FIXED_512,
        ChunkStrategy.SENTENCE_WINDOW,
        ChunkStrategy.SEMANTIC,
        ChunkStrategy.PARENT_CHILD,
    ]
    values = {strategy: chunk_record(record(), strategy) for strategy in strategies}
    assert len(values[ChunkStrategy.NATIVE]) == 1
    assert len(values[ChunkStrategy.FIXED_128]) > len(values[ChunkStrategy.FIXED_512])
    assert all(chunk.strategy is strategy for strategy, chunks in values.items() for chunk in chunks)
    assert all(chunk.parent_text for chunk in values[ChunkStrategy.PARENT_CHILD])


def test_relevance_is_metadata_not_content():
    item = record()
    item.relevance = 1
    chunk = chunk_record(item, ChunkStrategy.NATIVE)[0]
    assert chunk.relevance == 1
    assert "relevance" not in chunk.text.casefold()


def test_indic_combining_marks_remain_attached_to_tokens():
    assert chunk_tokens("लेखक कौन है?") == ["लेखक", "कौन", "है", "?"]
