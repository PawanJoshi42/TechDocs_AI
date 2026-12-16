from app.retrieval.retriever import retrieve_relevant_chunks
from app.retrieval.vector_store import get_qdrant_client
from evaluation.evaluate_retrieval import load_dataset, check_evidence


def inspect(item):
    chunks = retrieve_relevant_chunks(
        query=item["question"],
        top_k=5,
        document_id=item["document_id"],
    )

    # Order the same chunks by vector score alone
    by_vector = sorted(chunks, key=lambda c: c["score"], reverse=True)

    print(f"\nQuestion: {item['question']}")

    for rank, chunk in enumerate(chunks, start=1):
        evidence = check_evidence([chunk], item["expected_evidence"])
        print(
            f"\nRerank #{rank} | Vector #{by_vector.index(chunk) + 1}"
            f" | vector={chunk['score']:.4f}"
            f" | rerank={chunk['rerank_score']:.4f}"
        )
        print(f"Found: {evidence['matched_evidence']}")
        print(chunk["text"][-200:])


if __name__ == "__main__":
    try:
        inspect(load_dataset()[0])  # programming languages question
    finally:
        get_qdrant_client().close()
        get_qdrant_client.cache_clear()