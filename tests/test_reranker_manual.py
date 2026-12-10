from app.retrieval.retriever import retrieve_relevant_chunks
from app.retrieval.vector_store import (
    get_qdrant_client
)

query = "Which AI and machine learning technologies are mentioned in the CV?"

client = get_qdrant_client()

try:
    print("\n--- Complete Retrieval Pipeline ---")

    results = retrieve_relevant_chunks(
        query=query,
        top_k=5,
        retrieval_limit=20
    )

    print("\nUser Question:", query)
    print("Final Retrieved Chunks:", len(results))

    for index, result in enumerate(results, start=1):
        print(f"\n--- Result {index} ---")
        print("Reranking Score:", result["rerank_score"])
        print("Vector Score:", result["score"])
        print("Filename:", result["filename"])
        print("Page:", result["page_number"])
        print("Text:", result["text"])

finally:
    client.close()
    get_qdrant_client.cache_clear()
