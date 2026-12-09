
from app.ingestion.embedder import (
    generate_embeddings,
    generate_query_embedding
)

# Sample document chunks
chunks = [
    "FastAPI is a Python framework for building APIs.",
    "Python is a popular programming language.",
    "MongoDB is a NoSQL database."
]

# Generate document embeddings
embeddings = generate_embeddings(chunks)

print("Number of embeddings:", len(embeddings))
print("Dimensions:", len(embeddings[0]))

print("\nFirst embedding:")
print(embeddings[0][:10])

# Generate a user query embedding
query = "Which framework is used to build APIs?"

query_embedding = generate_query_embedding(query)

print("\nQuery embedding dimensions:", len(query_embedding))
print("Query embedding:", query_embedding[:10])
