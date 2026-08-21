from app.chunking import PassageRecord
from app.indexing import INDEX_STRATEGIES, merged_chunks, passage_id
from app.sparse import sparse_values, token_index


def test_merged_chunks_retains_every_strategy_without_duplicate_representations():
    record = PassageRecord(
        passage_id="en:test",
        query_id=None,
        text=(
            "Dr. Seuss wrote The Cat in the Hat. "
            "Theodor Seuss Geisel was his full name."
        ),
        language="en",
        source_lang="eng_Latn",
        target_lang="eng_Latn",
        relevance=None,
        metadata={"split": "validation"},
    )

    chunks = merged_chunks(record)
    represented = {strategy for chunk in chunks for strategy in chunk.strategies}

    assert represented == {strategy.value for strategy in INDEX_STRATEGIES}
    assert len({(chunk.text, chunk.parent_text) for chunk in chunks}) == len(chunks)
    assert all(chunk.split == "validation" for chunk in chunks)
    assert [chunk.point_id for chunk in chunks] == [
        chunk.point_id for chunk in merged_chunks(record)
    ]


def test_passage_and_sparse_ids_are_stable_and_unicode_aware():
    assert passage_id("hi", "  डॉ.  सीस  ") == passage_id("hi", "डॉ. सीस")
    assert token_index("लेखक") == token_index("लेखक")
    indices, values = sparse_values("लेखक लेखक पुस्तक")
    assert indices == sorted(indices)
    assert len(indices) == len(values) == 2
    assert max(values) > 1
