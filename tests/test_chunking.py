import pytest

from ragkit.chunking import chunk_document

DOC = """# Title

Intro paragraph.

## Section A

""" + ("Alpha sentence number one. " * 40) + """

## Section B

Short paragraph in B.
"""


def test_chunks_respect_size_and_keep_sections():
    chunks = chunk_document("doc", DOC, chunk_size=300, overlap=50)
    assert len(chunks) > 3
    assert {c.section for c in chunks} == {"Title", "Section A", "Section B"}
    # Overlap can push a chunk slightly past chunk_size, but never by more than the overlap.
    assert all(len(c.text) <= 300 + 50 + 2 for c in chunks)


def test_chunk_ids_are_unique_and_ordered():
    chunks = chunk_document("doc", DOC, chunk_size=300, overlap=50)
    assert [c.chunk_id for c in chunks] == [f"doc#{i}" for i in range(len(chunks))]


def test_overlap_carries_context_between_chunks():
    chunks = [c for c in chunk_document("doc", DOC, 300, 80) if c.section == "Section A"]
    assert len(chunks) >= 2
    tail = chunks[0].text[-40:].split()[-1]
    assert tail in chunks[1].text


def test_no_text_is_lost():
    text = "# H\n\none two three.\n\nfour five six."
    joined = " ".join(c.text for c in chunk_document("d", text, 1000, 0))
    for word in ("one", "three", "four", "six"):
        assert word in joined


@pytest.mark.parametrize("size,overlap", [(0, 0), (100, 100), (100, -1)])
def test_invalid_parameters(size, overlap):
    with pytest.raises(ValueError):
        chunk_document("d", "text", size, overlap)
