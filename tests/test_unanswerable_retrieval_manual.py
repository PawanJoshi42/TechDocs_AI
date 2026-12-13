from app.retrieval.retriever import retrieve_relevant_chunks
from app.retrieval.vector_store import get_qdrant_client

DOCUMENT_ID = "90e195fa61a64b0b9adf0ff58d898733"

query = "Which programming language does the candidate prefer the most?"

try:
    results = retrieve_relevant_chunks(
        query=query,
        top_k=5,
        retrieval_limit=20,
        document_id=DOCUMENT_ID
    )

    print("\n--- Retrieval Relevance Diagnostics ---")
    print(f"Question: {query}")
    print(f"Retrieved chunks: {len(results)}")

    for index, chunk in enumerate(results, start=1):
        print(f"\n--- Result {index} ---")
        print(f"Filename: {chunk['filename']}")
        print(f"Page: {chunk['page_number']}")
        print(f"Vector score: {chunk['score']:.4f}")
        print(f"Rerank score: {chunk['rerank_score']:.4f}")
        print(f"Content: {chunk['text']}")

finally:
    client = get_qdrant_client()
    client.close()
    get_qdrant_client.cache_clear()
