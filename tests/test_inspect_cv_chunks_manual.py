from app.retrieval.vector_store import (
    get_qdrant_client,
    COLLECTION_NAME
)

DOCUMENT_ID = "90e195fa61a64b0b9adf0ff58d898733"

try:
    client = get_qdrant_client()

    results, next_offset = client.scroll(
        collection_name=COLLECTION_NAME,
        scroll_filter=None,
        limit=100,
        with_payload=True,
        with_vectors=False
    )

    cv_chunks = [
        point.payload
        for point in results
        if point.payload["document_id"] == DOCUMENT_ID
    ]

    cv_chunks.sort(key=lambda item: item["chunk_id"])

    print("\n========== CV CHUNK INSPECTION ==========")
    print(f"Total CV chunks: {len(cv_chunks)}")

    for index, chunk in enumerate(cv_chunks, start=1):
        print(f"\n--- Chunk {index} ---")
        print(f"Chunk ID: {chunk['chunk_id']}")
        print(f"Filename: {chunk['filename']}")
        print(f"Page: {chunk['page_number']}")
        print(f"Character count: {len(chunk['text'])}")
        print(f"Content:\n{chunk['text']}")

finally:
    client.close()
    get_qdrant_client.cache_clear()
