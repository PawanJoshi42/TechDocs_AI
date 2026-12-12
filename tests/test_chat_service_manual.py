from app.services.chat_service import answer_question
from app.retrieval.vector_store import get_qdrant_client


try:
    print("\n--- Asking TechDocs AI ---")

    result = answer_question(
        query="What technical skills are mentioned in Demo_CV.pdf?",
        document_id="90e195fa61a64b0b9adf0ff58d898733"
    )

    print("\n--- Generated Answer ---")
    print(result["answer"])

    print("\n--- Verified Sources ---")

    for source in result["sources"]:
        print(f"Filename: {source['filename']}")
        print(f"Page: {source['page_number']}")
        print(f"Document ID: {source['document_id']}")
        print(f"Chunk ID: {source['chunk_id']}")
        print("-" * 40)

finally:
    client = get_qdrant_client()
    client.close()
    get_qdrant_client.cache_clear()