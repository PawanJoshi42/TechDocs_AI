import json

from app.retrieval.retriever import retrieve_relevant_chunks
from app.generation.prompt_builder import build_rag_prompt
from app.generation.llm import generate_response

# Below this, no chunk is even loosely related to the question.
MIN_RERANK_SCORE = -8.0


def parse_llm_output(raw: str, chunk_count: int):
    """Return (answer, used source numbers). Fall back to all sources."""
    try:
        data = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
        answer = str(data["answer"]).strip()
        used = [
            i for i in data.get("used_sources", [])
            if isinstance(i, int) and 1 <= i <= chunk_count
        ]
        return answer, used
    except (ValueError, KeyError, TypeError, AttributeError):
        return raw, list(range(1, chunk_count + 1))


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
    raw_answer = generate_response(prompt)
    answer, used_numbers = parse_llm_output(
        raw_answer, len(retrieved_chunks)
    )

    # Only the chunks the LLM reported using become sources.
    used_chunks = [retrieved_chunks[i - 1] for i in used_numbers]

    sources = []
    seen_sources = set()

    for chunk in used_chunks:
        source_key = chunk["chunk_id"]

        if source_key not in seen_sources:
            seen_sources.add(source_key)

            sources.append({
                "document_id": chunk["document_id"],
                "filename": chunk["filename"],
                "page_number": chunk["page_number"],
                "chunk_id": chunk["chunk_id"],
                "rerank_score": round(chunk["rerank_score"], 2),
                "preview": chunk["text"][:120]
            })

    return {
        "answer": answer,
        "sources": sources
    }