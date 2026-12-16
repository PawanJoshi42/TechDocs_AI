from collections import Counter

from app.retrieval.vector_store import COLLECTION_NAME, get_qdrant_client
from evaluation.evaluate_retrieval import load_dataset


def list_documents():
    client = get_qdrant_client()

    points, _ = client.scroll(
        collection_name=COLLECTION_NAME,
        limit=10000,
        with_payload=True,
        with_vectors=False,
    )

    counts = Counter(
        (p.payload["document_id"], p.payload["filename"]) for p in points
    )

    print("\nDocuments stored in Qdrant:")
    for (document_id, filename), count in counts.items():
        print(f"  {document_id} | {filename} | {count} chunks")

    print("\nDocument IDs used in dataset.json:")
    stored_ids = {document_id for document_id, _ in counts}
    for document_id in sorted({item["document_id"] for item in load_dataset()}):
        status = "FOUND" if document_id in stored_ids else "NOT IN QDRANT"
        print(f"  {document_id} -> {status}")


if __name__ == "__main__":
    try:
        list_documents()
    finally:
        get_qdrant_client().close()
        get_qdrant_client.cache_clear()