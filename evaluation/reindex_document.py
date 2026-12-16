from qdrant_client import models
from app.ingestion.loader import extract_text_from_pdf
from app.ingestion.text_cleaner import clean_text
from app.ingestion.chunker import split_text_by_sections
from app.ingestion.embedder import generate_embeddings
from app.retrieval.vector_store import (
    COLLECTION_NAME, get_qdrant_client, store_chunks,
)

DOCUMENT_ID = "90e195fa61a64b0b9adf0ff58d898733"
FILENAME = "Demo_CV.pdf"
PDF_PATH = f"data/uploads/{DOCUMENT_ID}.pdf"
CHUNK_SIZE = 400
OVERLAP = 60


def build_chunks():
    chunks = []
    for page in extract_text_from_pdf(PDF_PATH)["pages"]:
        texts = split_text_by_sections(
            clean_text(page["text"]),
            chunk_size=CHUNK_SIZE,
            overlap=OVERLAP,
            )
        for index, text in enumerate(texts, start=1):
            chunks.append({
                "chunk_id": f"{DOCUMENT_ID}_{page['page_number']}_{index}",
                "text": text,
                "document_id": DOCUMENT_ID,
                "filename": FILENAME,
                "page_number": page["page_number"],
            })
    return chunks


def reindex():
    chunks = build_chunks()

    # Embed first: if this fails, the old data is still safe
    embeddings = generate_embeddings([c["text"] for c in chunks])

    # Delete only this document's old points
    get_qdrant_client().delete(
        collection_name=COLLECTION_NAME,
        points_selector=models.FilterSelector(
            filter=models.Filter(must=[
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(value=DOCUMENT_ID),
                )
            ])
        ),
        wait=True,
    )

    print(f"Stored {store_chunks(chunks, embeddings)} chunks.")


if __name__ == "__main__":
    try:
        reindex()
    finally:
        get_qdrant_client().close()
        get_qdrant_client.cache_clear()