import atexit
from pathlib import Path

from fastembed import TextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from interview_prep_agent.chunking import chunk_markdown

model = TextEmbedding("BAAI/bge-small-en-v1.5")
client = QdrantClient(path="./qdrant_data")

COLLECTION = "notes"
VECTOR_SIZE = 384


def ingest(path: Path) -> int:
    """Read a file, chunk it, embed the chunks, and store them. Returns the chunk count."""
    text = path.read_text()
    chunks = chunk_markdown(text)
    vectors = list(model.embed(chunks))

    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)

    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
    )

    atexit.register(client.close)

    points = [
        PointStruct(id=i, vector=vector.tolist(), payload={"text": chunk})
        for i, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True))
    ]
    client.upsert(collection_name=COLLECTION, points=points)

    return len(chunks)


def retrieve(query: str, limit: int = 3) -> list[str]:
    """Return the text of the chunks most similar to the query."""
    if not client.collection_exists(COLLECTION):
        return []

    query_vector = next(iter(model.embed([query])))

    results = client.query_points(
        collection_name=COLLECTION,
        query=query_vector.tolist(),
        limit=limit,
    ).points

    return [r.payload["text"] for r in results if r.payload]
