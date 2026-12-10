from app.ingestion.embedder import (
    generate_embeddings,
    generate_query_embedding
)

from app.retrieval.vector_store import (
    create_collection,
    store_chunks,
    search_similar_chunks,
    get_qdrant_client,
    COLLECTION_NAME
)


client = get_qdrant_client()

try:
    # Step 1: Create the collection
    print("\n--- Creating Collection ---")
    print(create_collection())

    # Step 2: Prepare sample chunks
    chunks = [
        {
            "chunk_id": "test_fastapi_1",
            "text": "FastAPI is a modern Python framework for building APIs.",
            "document_id": "test_document_1",
            "filename": "fastapi_guide.pdf",
            "page_number": 1
        },
        {
            "chunk_id": "test_python_1",
            "text": "Python is a popular programming language.",
            "document_id": "test_document_2",
            "filename": "python_guide.pdf",
            "page_number": 2
        },
        {
            "chunk_id": "test_mongodb_1",
            "text": "MongoDB is a NoSQL database that stores documents.",
            "document_id": "test_document_3",
            "filename": "mongodb_guide.pdf",
            "page_number": 3
        }
    ]

    # Step 3: Generate embeddings
    print("\n--- Generating Embeddings ---")

    texts = [chunk["text"] for chunk in chunks]
    embeddings = generate_embeddings(texts)

    print("Generated embeddings:", len(embeddings))

    # Step 4: Store vectors in Qdrant
    print("\n--- Storing Vectors ---")

    stored_count = store_chunks(chunks, embeddings)

    print("Stored chunks:", stored_count)

    # Step 5: Search using a user question
    print("\n--- Searching Similar Chunks ---")

    query = "Which Python framework is used to build APIs?"

    query_embedding = generate_query_embedding(query)

    results = search_similar_chunks(
        query_embedding=query_embedding,
        limit=2
    )

    # Step 6: Display search results
    print("\nUser Question:", query)

    for index, result in enumerate(results, start=1):
        print(f"\nResult {index}")
        print("Similarity Score:", result["score"])
        print("Text:", result["text"])
        print("Filename:", result["filename"])
        print("Page:", result["page_number"])

finally:
    client.close()
    get_qdrant_client.cache_clear()
