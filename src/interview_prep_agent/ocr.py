"""Transcribe image-only PDFs by sending them to Claude as a document block."""

import base64
import hashlib
import os
import random
import threading
import time
from io import BytesIO
from pathlib import Path

import anthropic
from anthropic.types import DocumentBlockParam, Message, TextBlockParam
from pypdf import PdfReader, PdfWriter

CACHE_DIR = Path(".ocr_cache")

# Request limits for PDF input: 32 MB per request and 100 pages for 200K-context
# models. Base64 inflates by a third, so cap the raw bytes at 20 MB.
MAX_PAGES = 100
MAX_BYTES = 20 * 1024 * 1024
MAX_OUTPUT_TOKENS = 32_000

# How many files are transcribed at once. The scarce resource is the API's output
# tokens per minute, not CPU: each call streams ~12-15k output tokens, so a handful
# in flight saturates the limit and extra workers would just trade speed for 429s.
# Raise this if a batch's wall time shows headroom.
MAX_WORKERS = 3

# 429 handling: see _create_with_backoff.
MAX_RATE_LIMIT_RETRIES = 6
DEFAULT_BACKOFF_SECONDS = 5.0
MAX_BACKOFF_SECONDS = 120.0

NO_TEXT = "NO_TEXT"
PROMPT = (
    "Transcribe all the text in this PDF as markdown. Keep headings, lists, tables "
    "and code blocks. For a diagram or figure with no text, write one line like "
    "[diagram: what it shows]. Output only the transcription, in page order. "
    f"If the PDF has no readable text at all, output exactly {NO_TEXT}."
)


class OcrError(RuntimeError):
    """The transcription request failed or came back unusable."""


class RateLimitedError(OcrError):
    """Still rate limited after every retry. Not the file's fault: trying again later works."""


def _retry_delay(e: anthropic.RateLimitError, attempt: int) -> float:
    """How long to wait after a 429.

    The server tells us in the `retry-after` header (seconds) when capacity returns,
    so that beats any number we'd guess. A fixed sleep is wrong both ways: too short
    and we burn a retry on another 429, too long and workers sit idle. If the header
    is missing we fall back to exponential backoff (5s, 10s, 20s...).

    Jitter (+0-25%) matters because our workers hit the limit together: without it
    they'd all wake at the same instant and collide again.
    """
    header = e.response.headers.get("retry-after")
    try:
        base = float(header) if header else DEFAULT_BACKOFF_SECONDS * 2**attempt
    except ValueError:  # retry-after can also be an HTTP date; not worth parsing
        base = DEFAULT_BACKOFF_SECONDS * 2**attempt
    return min(base, MAX_BACKOFF_SECONDS) * (1 + random.random() * 0.25)


def _slice(reader: PdfReader, start: int, end: int) -> bytes:
    writer = PdfWriter()
    for page in reader.pages[start:end]:
        writer.add_page(page)
    buf = BytesIO()
    writer.write(buf)
    return buf.getvalue()


def split_pdf(data: bytes) -> list[bytes]:
    """Return the PDF as one or more pieces that each fit the request limits."""
    reader = PdfReader(BytesIO(data))
    pages = len(reader.pages)
    if pages <= MAX_PAGES and len(data) <= MAX_BYTES:
        return [data]

    def halve(start: int, end: int) -> list[bytes]:
        blob = _slice(reader, start, end)
        if end - start == 1 or (end - start <= MAX_PAGES and len(blob) <= MAX_BYTES):
            return [blob]
        mid = (start + end) // 2
        return halve(start, mid) + halve(mid, end)

    return halve(0, pages)


def _stream_with_backoff(
    content: list[DocumentBlockParam | TextBlockParam],
) -> Message:
    # Imported here so that importing the retriever never needs an API key.
    from interview_prep_agent.config import settings
    from interview_prep_agent.llm import client

    # The SDK already retries 429s twice with short waits. That is enough for a
    # blip but not when several workers share one per-minute budget, so on top of
    # it we wait out what the server asks for and retry, rather than give up and
    # make a healthy file look unreadable. A 429 arrives before any tokens are
    # generated, so a retry wastes nothing.
    attempt = 0
    while True:
        try:
            with client.messages.stream(
                model=settings.model,
                max_tokens=MAX_OUTPUT_TOKENS,
                messages=[{"role": "user", "content": content}],
            ) as stream:
                return stream.get_final_message()
        except anthropic.RateLimitError as e:
            if attempt == MAX_RATE_LIMIT_RETRIES:
                raise RateLimitedError(
                    f"rate limited after {MAX_RATE_LIMIT_RETRIES} retries; try again shortly"
                ) from e
            time.sleep(_retry_delay(e, attempt))
            attempt += 1
        except anthropic.APIError as e:
            raise OcrError(f"transcription request failed: {e}") from e


def _transcribe_piece(data: bytes) -> str:
    content: list[DocumentBlockParam | TextBlockParam] = [
        {
            "type": "document",
            "source": {
                "type": "base64",
                "media_type": "application/pdf",
                "data": base64.standard_b64encode(data).decode(),
            },
        },
        {"type": "text", "text": PROMPT},
    ]

    response = _stream_with_backoff(content)
    if response.stop_reason in ("max_tokens", "refusal"):
        raise OcrError(f"transcription stopped early ({response.stop_reason})")
    text = "\n".join(b.text for b in response.content if b.type == "text").strip()
    return "" if text == NO_TEXT else text


# One lock per file content. Without it, two workers given identical PDFs would both
# miss the cache and pay for the same transcription twice; with it the second waits,
# then finds the first one's cached result.
_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def _lock_for(key: str) -> threading.Lock:
    with _locks_guard:
        return _locks.setdefault(key, threading.Lock())


def transcribe_pdf(data: bytes) -> str:
    """Transcribe a PDF, reusing a stored result if these exact bytes were done before.

    Safe to call from several threads. The result is cached as soon as this file
    finishes, independent of any other file in the batch, so a run that is killed
    midway keeps everything it had completed.
    """
    key = hashlib.sha256(data).hexdigest()
    cached = CACHE_DIR / f"{key}.md"
    if cached.exists():
        return cached.read_text()

    with _lock_for(key):
        if cached.exists():  # another worker finished this exact file while we waited
            return cached.read_text()
        text = "\n\n".join(_transcribe_piece(piece) for piece in split_pdf(data))
        if text.strip():
            CACHE_DIR.mkdir(exist_ok=True)
            # Write-then-rename: a process killed mid-write must not leave a half
            # file that the exists() check above would later trust as complete.
            tmp = cached.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
            tmp.write_text(text)
            tmp.replace(cached)
        return text
