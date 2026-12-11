from app.generation.prompt_builder import build_rag_prompt

query = "What is FastAPI used for?"

retrieved_chunks = [
    {
        "filename": "fastapi_guide.pdf",
        "page_number": 12,
        "text": (
            "FastAPI is a modern Python framework "
            "for building APIs. It supports automatic "
            "API documentation and data validation."
        )
    },
    {
        "filename": "fastapi_guide.pdf",
        "page_number": 15,
        "text": (
            "FastAPI uses Pydantic models for "
            "request data validation."
        )
    }
]

prompt = build_rag_prompt(
    query=query,
    retrieved_chunks=retrieved_chunks
)

print("\n--- Generated RAG Prompt ---")
print(prompt)
