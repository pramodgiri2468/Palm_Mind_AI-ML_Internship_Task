import pytest

from app.core.exceptions import InvalidChunkingConfigError
from app.schemas.document import ChunkingStrategy
from app.services.chunking import FixedSizeChunker, SentenceChunker, get_chunker

SAMPLE = (
    "Retrieval augmented generation combines search with language models. "
    "First, documents are split into chunks. Then every chunk is embedded. "
    "At question time, the most similar chunks are retrieved! "
    "Finally, the language model writes an answer using those chunks? "
) * 5


def test_fixed_chunks_respect_size_and_cover_text() -> None:
    chunks = FixedSizeChunker(chunk_size=100, chunk_overlap=20).chunk(SAMPLE)
    assert len(chunks) > 1
    assert all(len(c) <= 100 for c in chunks)
    # The last words of the text must be in the last chunk (nothing lost).
    assert chunks[-1].endswith("chunks?")


def test_fixed_chunks_overlap() -> None:
    chunks = FixedSizeChunker(chunk_size=100, chunk_overlap=30).chunk(SAMPLE)
    for previous, current in zip(chunks, chunks[1:], strict=False):
        # Some words at the end of one chunk re-appear at the start of the next.
        assert previous.split()[-1] in current


def test_sentence_chunks_keep_sentences_whole() -> None:
    chunks = SentenceChunker(chunk_size=150, chunk_overlap=0).chunk(SAMPLE)
    assert len(chunks) > 1
    assert all(len(c) <= 150 for c in chunks)
    assert all(c[-1] in ".!?" for c in chunks)


def test_sentence_chunks_overlap_by_whole_sentences() -> None:
    chunks = SentenceChunker(chunk_size=200, chunk_overlap=80).chunk(SAMPLE)
    for previous, current in zip(chunks, chunks[1:], strict=False):
        last_sentence_of_previous = previous.split(". ")[-1]
        assert current.startswith(last_sentence_of_previous) or len(last_sentence_of_previous) > 80


def test_sentence_chunker_splits_very_long_sentence() -> None:
    long_sentence = "word " * 300
    chunks = SentenceChunker(chunk_size=100, chunk_overlap=10).chunk(long_sentence)
    assert all(len(c) <= 100 for c in chunks)


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (100, -1), (100, 100), (100, 150)])
def test_invalid_config_raises(size: int, overlap: int) -> None:
    with pytest.raises(InvalidChunkingConfigError):
        get_chunker(ChunkingStrategy.FIXED, size, overlap)


def test_factory_returns_right_class() -> None:
    assert isinstance(get_chunker(ChunkingStrategy.FIXED, 100, 10), FixedSizeChunker)
    assert isinstance(get_chunker(ChunkingStrategy.SENTENCE, 100, 10), SentenceChunker)
