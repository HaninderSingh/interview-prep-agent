from interview_prep_agent.chunking import chunk_markdown, chunk_text, split_sections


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


def test_no_headings_yields_one_unlabelled_section() -> None:
    text = "Just a paragraph.\n\nAnd another one."
    assert split_sections(text) == [("", "Just a paragraph.\n\nAnd another one.")]


def test_text_before_first_heading_gets_empty_breadcrumb() -> None:
    sections = split_sections("Intro line.\n\n# First\n\nBody.")
    assert sections[0] == ("", "Intro line.")
    assert sections[-1] == ("First", "Body.")


def test_nested_headings_build_a_breadcrumb() -> None:
    sections = split_sections("# Parent\n\n## Child\n\nBody.")
    assert sections[-1] == ("Parent > Child", "Body.")


def test_sibling_headings_do_not_nest_when_levels_skip() -> None:
    text = "# Project\n\n### First\n\nOne.\n\n### Second\n\nTwo."
    sections = dict(split_sections(text))
    assert sections["Project > First"] == "One."
    assert sections["Project > Second"] == "Two."


def test_every_chunk_in_a_section_carries_the_breadcrumb() -> None:
    text = "# Topic\n\n" + "word " * 400
    chunks = chunk_markdown(text, size=200, overlap=50)
    assert len(chunks) > 1
    assert all(c.startswith("Topic\n\n") for c in chunks)


def test_chunks_are_not_prefixed_without_headings() -> None:
    assert chunk_markdown("plain text, no headings") == ["plain text, no headings"]


def test_empty_text_produces_no_chunks() -> None:
    assert chunk_markdown("") == []


def test_whitespace_only_text_produces_no_chunks() -> None:
    assert chunk_markdown("   \n\n  \n") == []


def test_heading_with_no_content_produces_no_chunks() -> None:
    assert chunk_markdown("# Topic\n\n## Sub\n") == []


def test_heading_level_jump_builds_a_two_part_breadcrumb() -> None:
    sections = split_sections("# Top\n\n###### Deep\n\nBody.")
    assert sections[-1] == ("Top > Deep", "Body.")


def test_windows_line_endings_are_normalised() -> None:
    sections = split_sections("# Topic\r\n\r\nBody line.\r\n")
    assert sections[-1] == ("Topic", "Body line.")


def test_a_single_long_line_still_terminates() -> None:
    chunks = chunk_markdown("x" * 5000)
    assert len(chunks) > 1
    assert all(chunks)


def test_table_only_section_is_chunked_with_its_breadcrumb() -> None:
    rows = "\n".join(f"| row {i} | value {i} |" for i in range(60))
    chunks = chunk_markdown(f"# Spec\n\n{rows}")
    assert len(chunks) > 1
    assert all(c.startswith("Spec\n\n") for c in chunks)
