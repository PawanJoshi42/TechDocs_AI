from app.retrieval.retriever import retrieve_relevant_chunks
from app.generation.prompt_builder import build_rag_prompt
from app.generation.llm import generate_response

def answer_question(query: str) -> dict:
    """
    Answer a user's question using retrieved document context.
    """

    if not query or not query.strip():
        raise ValueError("Question cannot be empty.")

    # Step 1: Retrieve and rerank relevant document chunks
    retrieved_chunks = retrieve_relevant_chunks(
        query=query,
        top_k=5,
        retrieval_limit=20
    )

    # Step 2: Handle cases where no chunks were retrieved
    if not retrieved_chunks:
        return {
            "answer": (
                "I couldn't find relevant information "
                "in the uploaded documents to answer your question."
            ),
            "sources": []
        }

    # Step 3: Build a prompt using the retrieved context
    prompt = build_rag_prompt(
        query=query,
        retrieved_chunks=retrieved_chunks
    )

    # Step 4: Send the prompt to Groq
    answer = generate_response(prompt)

    # Step 5: Collect source references
    sources = []
    seen_sources = set()

    for chunk in retrieved_chunks:
        source_key = (
            chunk["filename"],
            chunk["page_number"]
        )

        if source_key not in seen_sources:
            seen_sources.add(source_key)

            sources.append({
                "filename": chunk["filename"],
                "page_number": chunk["page_number"]
            })

    return {
        "answer": answer,
        "sources": sources
    }
