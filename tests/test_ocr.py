from io import BytesIO
from pathlib import Path

import pytest
from pypdf import PdfReader, PdfWriter

from interview_prep_agent import ocr
from interview_prep_agent.retriever import EmptyExtractionError, load_text


def blank_pdf(pages: int) -> bytes:
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=100, height=100)
    buf = BytesIO()
    writer.write(buf)
    return buf.getvalue()


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ocr, "CACHE_DIR", tmp_path / "cache")


def stub_transcriber(monkeypatch: pytest.MonkeyPatch, text: str) -> list[int]:
    calls: list[int] = []

    def fake(data: bytes) -> str:
        calls.append(len(PdfReader(BytesIO(data)).pages))
        return text

    monkeypatch.setattr(ocr, "_transcribe_piece", fake)
    return calls


def test_the_same_bytes_are_transcribed_only_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = stub_transcriber(monkeypatch, "handwritten notes about caching")
    data = blank_pdf(2)
    assert ocr.transcribe_pdf(data) == ocr.transcribe_pdf(data)
    assert len(calls) == 1


def test_an_oversized_pdf_is_split_and_rejoined(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ocr, "MAX_PAGES", 2)
    calls = stub_transcriber(monkeypatch, "piece")
    assert ocr.transcribe_pdf(blank_pdf(5)) == "\n\n".join(["piece"] * len(calls))
    assert sum(calls) == 5
    assert max(calls) <= 2


def test_ocr_is_not_tried_unless_asked_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = stub_transcriber(monkeypatch, "x" * 50)
    p = tmp_path / "scan.pdf"
    p.write_bytes(blank_pdf(1))
    with pytest.raises(EmptyExtractionError):
        load_text(p)
    assert calls == []
    assert load_text(p, ocr_fallback=True) == "x" * 50


def test_a_pdf_with_nothing_even_after_ocr_still_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stub_transcriber(monkeypatch, "")
    p = tmp_path / "blank.pdf"
    p.write_bytes(blank_pdf(1))
    with pytest.raises(EmptyExtractionError):
        load_text(p, ocr_fallback=True)
