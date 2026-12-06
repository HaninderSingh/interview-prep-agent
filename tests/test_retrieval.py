from pathlib import Path

import pytest

from interview_prep_agent.retriever import get_client, ingest, retrieve

FIXTURE = Path(__file__).parent / "fixtures" / "notes.md"
COLLECTION = "test_notes"


@pytest.fixture(scope="module", autouse=True)
def ingested() -> None:
    ingest(FIXTURE, collection=COLLECTION)


def test_a_table_row_is_retrievable_through_its_breadcrumb() -> None:
    chunks = retrieve("inventory counting variance thresholds", collection=COLLECTION)
    assert any("ZEBRA-7781" in c for c in chunks)


def test_every_retrieved_chunk_carries_a_breadcrumb() -> None:
    chunks = retrieve("batch picking", collection=COLLECTION)
    assert chunks
    assert all(c.startswith(("1. ", "2. ", "3. ")) for c in chunks)


def test_retrieval_routes_to_the_right_section() -> None:
    chunks = retrieve("dock appointment for a carrier arrival", collection=COLLECTION)
    assert any(c.startswith("3. Dock Scheduling") for c in chunks)


def test_an_unrelated_query_still_returns_results() -> None:
    chunks = retrieve("how to bake sourdough bread", collection=COLLECTION)
    assert chunks


def test_a_missing_collection_returns_nothing() -> None:
    assert retrieve("anything", collection="does_not_exist") == []


def test_append_adds_to_the_collection_instead_of_replacing_it() -> None:
    name = "test_notes_append"
    first = ingest(FIXTURE, collection=name)
    second = ingest(FIXTURE, collection=name, append=True)
    assert get_client().count(name).count == first + second
    assert ingest(FIXTURE, collection=name) == first
    assert get_client().count(name).count == first
