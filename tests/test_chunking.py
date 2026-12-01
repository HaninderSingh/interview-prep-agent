from interview_prep_agent.chunking import chunk_text


def test_short_text_returns_one_chunk() -> None:
    text = "This is a short text."
    assert chunk_text(text, size=500, overlap=100) == [text]


def test_exact_chunk_count() -> None:
    assert len(chunk_text("abcdefghij", size=4, overlap=1)) == 3


def test_chunks_overlap() -> None:
    text = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"
    chunks = chunk_text(text, size=30, overlap=10)

    assert len(chunks) >= 2
    first_word_of_second = chunks[1].split()[0]
    assert first_word_of_second in chunks[0]


def test_no_chunk_starts_mid_word() -> None:
    text = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi"
    chunks = chunk_text(text, size=30, overlap=10)

    for chunk in chunks[1:]:
        assert not chunk.startswith(" ")


def test_covers_whole_text() -> None:
    text = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
    chunks = chunk_text(text, size=25, overlap=5)

    assert text.startswith(chunks[0])
    assert text.endswith(chunks[-1])
