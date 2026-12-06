from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Self

import anthropic
import httpx2
import pytest
from pypdf import PdfReader, PdfWriter

from interview_prep_agent import ocr
from interview_prep_agent.retriever import EmptyExtractionError, load_text, load_texts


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


def rate_limit_error(retry_after: str | None) -> anthropic.RateLimitError:
    headers = {"retry-after": retry_after} if retry_after else {}
    response = httpx2.Response(
        429, headers=headers, request=httpx2.Request("POST", "https://x")
    )
    return anthropic.RateLimitError("slow down", response=response, body=None)


def test_retry_delay_follows_the_retry_after_header() -> None:
    delay = ocr._retry_delay(rate_limit_error("10"), attempt=0)
    assert 10 <= delay <= 12.5  # header value plus up to 25% jitter


def test_retry_delay_without_a_header_backs_off_exponentially() -> None:
    first = ocr._retry_delay(rate_limit_error(None), attempt=0)
    third = ocr._retry_delay(rate_limit_error(None), attempt=2)
    assert third > first * 2


def test_a_rate_limited_piece_is_retried_not_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from interview_prep_agent import llm

    attempts: list[int] = []

    class FakeStream:
        def __enter__(self) -> Self:
            attempts.append(1)
            if len(attempts) < 3:
                raise rate_limit_error("0")
            return self

        def __exit__(self, *a: object) -> None:
            return None

        def get_final_message(self) -> SimpleNamespace:
            block = SimpleNamespace(type="text", text="transcribed")
            return SimpleNamespace(stop_reason="end_turn", content=[block])

    monkeypatch.setattr(
        llm,
        "client",
        SimpleNamespace(messages=SimpleNamespace(stream=lambda **kw: FakeStream())),
    )
    monkeypatch.setattr(ocr.time, "sleep", lambda s: None)
    assert ocr._transcribe_piece(blank_pdf(1)) == "transcribed"
    assert len(attempts) == 3


def test_persistent_rate_limiting_is_reported_as_such(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from interview_prep_agent import llm

    class AlwaysLimited:
        def __enter__(self) -> None:
            raise rate_limit_error("0")

        def __exit__(self, *a: object) -> None:
            return None

    monkeypatch.setattr(
        llm,
        "client",
        SimpleNamespace(messages=SimpleNamespace(stream=lambda **kw: AlwaysLimited())),
    )
    monkeypatch.setattr(ocr.time, "sleep", lambda s: None)
    with pytest.raises(ocr.RateLimitedError):
        ocr._transcribe_piece(blank_pdf(1))


def test_identical_files_in_parallel_are_transcribed_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = stub_transcriber(monkeypatch, "same notes")
    data = blank_pdf(1)
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(ocr.transcribe_pdf, [data] * 4))
    assert results == ["same notes"] * 4
    assert len(calls) == 1


def test_load_texts_isolates_failures_and_reports_each_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    good = tmp_path / "a.md"
    good.write_text("some notes")
    blank = tmp_path / "b.pdf"
    blank.write_bytes(blank_pdf(1))
    monkeypatch.setattr(ocr, "_transcribe_piece", lambda data: "")  # unreadable

    seen: list[tuple[int, int]] = []
    results = load_texts(
        [good, blank], ocr_fallback=True, on_done=lambda d, n, p: seen.append((d, n))
    )

    assert results[0] == "some notes"
    assert isinstance(results[1], EmptyExtractionError)
    assert sorted(seen) == [(1, 2), (2, 2)]
