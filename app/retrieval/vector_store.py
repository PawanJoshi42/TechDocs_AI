from functools import lru_cache
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5
from qdrant_client import QdrantClient, models

# Project root directory
BASE_DIR = Path(__file__).resolve().parents[2]

# Local database storage location
DB_PATH = BASE_DIR / "data" / "qdrant"

COLLECTION_NAME = "techdocs_chunks"
VECTOR_SIZE = 384


@lru_cache(maxsize=1)
def get_qdrant_client():
    """
    Create and reuse a local Qdrant client.
    """

    DB_PATH.mkdir(parents=True, exist_ok=True)

    return QdrantClient(path=str(DB_PATH))


def create_collection():
    """
    Create the collection if it does not already exist.
    """

    client = get_qdrant_client()

    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=VECTOR_SIZE,
                distance=models.Distance.COSINE
            )
        )

    return {
        "collection_name": COLLECTION_NAME,
        "status": "ready"
    }


def store_chunks(chunks: list[dict], embeddings: list[list[float]]):
    """
    Store document vectors and metadata in Qdrant.
    """

    if len(chunks) != len(embeddings):
        raise ValueError("Number of chunks and embeddings must match.")

    if not chunks:
        return 0

    client = get_qdrant_client()

    points = []

    for chunk, embedding in zip(chunks, embeddings):

        point_id = str(uuid5(NAMESPACE_URL, chunk["chunk_id"]))

        points.append(
            models.PointStruct(
                id=point_id,
                vector=embedding,
                payload={
                    "chunk_id": chunk["chunk_id"],
                    "text": chunk["text"],
                    "document_id": chunk["document_id"],
                    "filename": chunk["filename"],
                    "page_number": chunk["page_number"]
                }
            )
        )

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points,
        wait=True
    )

    return len(points)


def search_similar_chunks(
    query_embedding: list[float],
    limit: int = 5,
    document_id: str | None = None
):
    client = get_qdrant_client()

    # Search only inside the selected document when document_id is provided.
    query_filter = None

    if document_id:
        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(value=document_id)
                )
            ]
        )

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding,
        query_filter=query_filter,
        limit=limit,
        with_payload=True
    )

    return [
        {
            "score": point.score,
            "chunk_id": point.payload["chunk_id"],
            "text": point.payload["text"],
            "document_id": point.payload["document_id"],
            "filename": point.payload["filename"],
            "page_number": point.payload["page_number"]
        }
        for point in results.points
    ]

