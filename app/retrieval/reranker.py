from functools import lru_cache
from sentence_transformers import CrossEncoder

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

@lru_cache(maxsize=1)
def get_reranking_model():
    """
    Load and reuse the Cross-Encoder model.
    """
    return CrossEncoder(MODEL_NAME)


def rerank_chunks(
    query: str,
    chunks: list[dict],
    top_k: int = 5
) -> list[dict]:
    """
    Rerank retrieved chunks based on their relevance to the query.
    """

    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    if not chunks:
        return []

    model = get_reranking_model()

    # Create question-chunk pairs
    pairs = [
        [query, chunk["text"]]
        for chunk in chunks
    ]

    # Calculate relevance scores
    scores = model.predict(pairs)

    # Attach reranking scores to the chunks
    reranked_chunks = []

    for chunk, score in zip(chunks, scores):
        result = chunk.copy()
        result["rerank_score"] = float(score)
        reranked_chunks.append(result)

    # Sort by relevance score, highest first
    reranked_chunks.sort(
        key=lambda item: item["rerank_score"],
        reverse=True
    )

    return reranked_chunks[:top_k]
