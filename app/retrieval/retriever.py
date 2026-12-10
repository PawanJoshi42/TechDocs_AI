from app.ingestion.embedder import generate_query_embedding
from app.retrieval.vector_store import search_similar_chunks
from app.retrieval.reranker import rerank_chunks

def retrieve_relevant_chunks(
    query: str,
    top_k: int = 5,
    retrieval_limit: int = 20
) -> list[dict]:
    """
    Retrieve candidate chunks from Qdrant and rerank them
    using a Cross-Encoder.
    """

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    if retrieval_limit <= 0:
        raise ValueError("retrieval_limit must be greater than zero.")

    if top_k > retrieval_limit:
        raise ValueError(
            "top_k cannot be greater than retrieval_limit."
        )

    # Step 1: Generate query embedding
    query_embedding = generate_query_embedding(query)

    # Step 2: Retrieve candidate chunks from Qdrant
    retrieved_chunks = search_similar_chunks(
        query_embedding=query_embedding,
        limit=retrieval_limit
    )

    # Step 3: Rerank candidates using Cross-Encoder
    reranked_chunks = rerank_chunks(
        query=query,
        chunks=retrieved_chunks,
        top_k=top_k
    )

    # Step 4: Return the highest-ranked chunks
    return reranked_chunks
