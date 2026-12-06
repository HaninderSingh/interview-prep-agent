"""Transcribe image-only PDFs by sending them to Claude as a document block."""

import base64
import hashlib
from io import BytesIO
from pathlib import Path

import anthropic
from pypdf import PdfReader, PdfWriter

CACHE_DIR = Path(".ocr_cache")

# Request limits for PDF input: 32 MB per request and 100 pages for 200K-context
# models. Base64 inflates by a third, so cap the raw bytes at 20 MB.
MAX_PAGES = 100
MAX_BYTES = 20 * 1024 * 1024
MAX_OUTPUT_TOKENS = 32_000

NO_TEXT = "NO_TEXT"
PROMPT = (
    "Transcribe all the text in this PDF as markdown. Keep headings, lists, tables "
    "and code blocks. For a diagram or figure with no text, write one line like "
    "[diagram: what it shows]. Output only the transcription, in page order. "
    f"If the PDF has no readable text at all, output exactly {NO_TEXT}."
)


class OcrError(RuntimeError):
    """The transcription request failed or came back unusable."""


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


def _transcribe_piece(data: bytes) -> str:
    # Imported here so that importing the retriever never needs an API key.
    from interview_prep_agent.config import settings
    from interview_prep_agent.llm import client

    try:
        with client.messages.stream(
            model=settings.model,
            max_tokens=MAX_OUTPUT_TOKENS,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "document",
                            "source": {
                                "type": "base64",
                                "media_type": "application/pdf",
                                "data": base64.standard_b64encode(data).decode(),
                            },
                        },
                        {"type": "text", "text": PROMPT},
                    ],
                }
            ],
        ) as stream:
            response = stream.get_final_message()
    except anthropic.APIError as e:
        raise OcrError(f"transcription request failed: {e}") from e

    if response.stop_reason in ("max_tokens", "refusal"):
        raise OcrError(f"transcription stopped early ({response.stop_reason})")
    text = "\n".join(b.text for b in response.content if b.type == "text").strip()
    return "" if text == NO_TEXT else text


def transcribe_pdf(data: bytes) -> str:
    """Transcribe a PDF, reusing a stored result if these exact bytes were done before."""
    cached = CACHE_DIR / f"{hashlib.sha256(data).hexdigest()}.md"
    if cached.exists():
        return cached.read_text()

    text = "\n\n".join(_transcribe_piece(piece) for piece in split_pdf(data))
    if text.strip():
        CACHE_DIR.mkdir(exist_ok=True)
        cached.write_text(text)
    return text
