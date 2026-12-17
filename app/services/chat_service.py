from app.retrieval.retriever import retrieve_relevant_chunks
from app.generation.prompt_builder import build_rag_prompt
from app.generation.llm import generate_response

MIN_RERANK_SCORE = -8.0

def answer_question(
    query: str,
    document_id: str | None = None
) -> dict:

    if not query or not query.strip():
        raise ValueError("Question cannot be empty.")

    # Retrieve chunks, optionally filtering by document ID.
    retrieved_chunks = retrieve_relevant_chunks(
        query=query,
        top_k=5,
        retrieval_limit=20,
        document_id=document_id
    )

    if (
        not retrieved_chunks
        or max(c["rerank_score"] for c in retrieved_chunks) < MIN_RERANK_SCORE
    ):
        return {
            "answer": (
                "I could not find relevant information "
                "in the selected document(s)."
            ),
            "sources": []
        }

    # Build the prompt using retrieved document content.
    prompt = build_rag_prompt(
        query=query,
        retrieved_chunks=retrieved_chunks
    )

    # Generate the answer using Groq.
    answer = generate_response(prompt)

    # Collect unique source references.
    
    
    # Build source references directly from retrieved chunks.
    sources = []
    seen_sources = set()

    for chunk in retrieved_chunks:
        source_key = (
            chunk["document_id"],
            chunk["filename"],
            chunk["page_number"]
        )

        if source_key not in seen_sources:
            seen_sources.add(source_key)

            sources.append({
                "document_id": chunk["document_id"],
                "filename": chunk["filename"],
                "page_number": chunk["page_number"],
                "chunk_id": chunk["chunk_id"]
            })

    return {
        "answer":answer,
        "sources":sources
    }


