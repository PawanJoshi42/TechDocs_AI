from app.ingestion.chunker import split_text_into_chunks
from app.ingestion.text_cleaner import clean_text

sample_text = """
FastAPI is a modern Python web framework.

It supports automatic API documentation.

It uses Pydantic for data validation.

Dependencies can be declared using Depends().
"""

cleaned = clean_text(sample_text)

chunks = split_text_into_chunks(
    cleaned,
    chunk_size=80,
    overlap=20
)

print("Total chunks:", len(chunks))

for index, chunk in enumerate(chunks, start=1):

    print(f"\n--- Chunk {index} ---")

    print(chunk)
