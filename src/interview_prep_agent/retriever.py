import atexit
import uuid
from pathlib import Path

from fastembed import TextEmbedding
from pypdf import PdfReader
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from interview_prep_agent.chunking import chunk_markdown

_model: TextEmbedding | None = None
_client: QdrantClient | None = None

COLLECTION = "notes"
VECTOR_SIZE = 384


def get_model() -> TextEmbedding:
    global _model
    if _model is None:
        _model = TextEmbedding("BAAI/bge-small-en-v1.5")
    return _model


def get_client() -> QdrantClient:
    global _client
    if _client is None:
        _client = QdrantClient(path="./qdrant_data")
        atexit.register(_client.close)
    return _client


MIN_EXTRACTED_CHARS = 20


class EmptyExtractionError(ValueError):
    """A PDF yielded no usable text, so using it would silently give an empty corpus."""


def load_text(path: Path, ocr_fallback: bool = False) -> str:
    """Read a notes or job description file. PDFs go through pypdf; the rest as text.

    With ocr_fallback, a PDF that pypdf finds no text in is transcribed by Claude.
    """
    if path.suffix.lower() != ".pdf":
        return path.read_text()

    text = "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    if ocr_fallback and len(text.strip()) < MIN_EXTRACTED_CHARS:
        from interview_prep_agent.ocr import transcribe_pdf

        text = transcribe_pdf(path.read_bytes())
    if len(text.strip()) < MIN_EXTRACTED_CHARS:
        raise EmptyExtractionError(
            f"{path.name} has no extractable text. It may be a scan; "
            "try a text-based PDF or paste the content into a .md or .txt file."
        )
    return text


def ingest(
    path: Path,
    collection: str = COLLECTION,
    append: bool = False,
    ocr_fallback: bool = False,
) -> int:
    """Read a file, chunk it, embed the chunks, and store them. Returns the chunk count.

    By default the collection is recreated. With append=True the chunks are added to
    what is already there (the collection is created if missing).
    """
    text = load_text(path, ocr_fallback)
    chunks = chunk_markdown(text)
    vectors = list(get_model().embed(chunks))

    client = get_client()
    exists = client.collection_exists(collection)
    if exists and not append:
        client.delete_collection(collection)
        exists = False
    if not exists:
        client.create_collection(
            collection_name=collection,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )

    # Random IDs: no offset arithmetic, so appends can never overwrite earlier points.
    points = [
        PointStruct(
            id=str(uuid.uuid4()), vector=vector.tolist(), payload={"text": chunk}
        )
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]
    client.upsert(collection_name=collection, points=points)

    return len(chunks)


def retrieve(query: str, limit: int = 3, collection: str = COLLECTION) -> list[str]:
    """Return the text of the chunks most similar to the query."""
    if not get_client().collection_exists(collection):
        return []

    query_vector = next(iter(get_model().embed([query])))

    results = (
        get_client()
        .query_points(
            collection_name=collection,
            query=query_vector.tolist(),
            limit=limit,
        )
        .points
    )

    return [r.payload["text"] for r in results if r.payload]
