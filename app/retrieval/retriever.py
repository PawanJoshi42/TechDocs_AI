
from app.ingestion.embedder import generate_query_embedding
from app.retrieval.vector_store import search_similar_chunks
from app.retrieval.reranker import rerank_chunks


def retrieve_relevant_chunks(
    query: str,
    top_k: int = 5,
    retrieval_limit: int = 20,
    document_id: str | None = None
) -> list[dict]:

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    if retrieval_limit <= 0:
        raise ValueError("retrieval_limit must be greater than zero.")

    if top_k > retrieval_limit:
        raise ValueError("top_k cannot be greater than retrieval_limit.")

    query_embedding = generate_query_embedding(query)

    retrieved_chunks = search_similar_chunks(
        query_embedding=query_embedding,
        limit=retrieval_limit,
        document_id=document_id
    )

    reranked_chunks = rerank_chunks(
        query=query,
        chunks=retrieved_chunks,
        top_k=top_k
    )

    return reranked_chunks
