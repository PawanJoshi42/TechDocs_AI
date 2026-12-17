from app.retrieval.retriever import retrieve_relevant_chunks
from app.retrieval.vector_store import get_qdrant_client
from evaluation.evaluate_retrieval import load_dataset


def analyze():
    rows = []

    for number, item in enumerate(load_dataset(), start=1):
        chunks = retrieve_relevant_chunks(
            query=item["question"],
            top_k=5,
            document_id=item["document_id"],
        )

        rows.append({
            "number": number,
            "answerable": item["answerable"],
            "top_rerank": max(c["rerank_score"] for c in chunks),
            "top_vector": max(c["score"] for c in chunks),
            "question": item["question"],
        })

    print("\n  Q | answerable | top rerank | top vector | question")
    for row in sorted(rows, key=lambda r: r["top_rerank"], reverse=True):
        print(
            f"{row['number']:>3} | {str(row['answerable']):>10} |"
            f" {row['top_rerank']:>10.2f} | {row['top_vector']:>10.4f} |"
            f" {row['question'][:55]}"
        )


if __name__ == "__main__":
    try:
        analyze()
    finally:
        get_qdrant_client().close()
        get_qdrant_client.cache_clear()