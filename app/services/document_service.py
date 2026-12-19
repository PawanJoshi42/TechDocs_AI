from pathlib import Path
import hashlib
from app.ingestion.loader import extract_text_from_pdf
from qdrant_client import models
from app.ingestion.text_cleaner import clean_text
from app.ingestion.chunker import split_text_by_sections
from app.ingestion.embedder import generate_embeddings
from app.retrieval.vector_store import (
    COLLECTION_NAME,
    create_collection,
    get_qdrant_client,
    store_chunks,
)


BASE_DIR = Path(__file__).resolve().parents[2]
UPLOAD_DIR = BASE_DIR / "data" / "uploads"

def count_document_chunks(document_id: str) -> int:
    """Return how many chunks are stored for a document (0 if none)."""

    client = get_qdrant_client()

    if not client.collection_exists(COLLECTION_NAME):
        return 0

    return client.count(
        collection_name=COLLECTION_NAME,
        count_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(value=document_id),
                )
            ]
        ),
        exact=True,
    ).count

def process_uploaded_pdf(filename: str, file_content: bytes) -> dict:
    """
    Upload a PDF, extract and clean its text, create chunks,
    generate embeddings, and store them in Qdrant.
    """

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    # The ID comes from the file's content, so the same file always
    # gets the same ID and duplicates can be detected.
    document_id = hashlib.sha256(file_content).hexdigest()[:32]

    existing_chunks = count_document_chunks(document_id)

    if existing_chunks > 0:
        return {
            "document_id": document_id,
            "filename": filename,
            "total_chunks": existing_chunks,
            "already_exists": True,
        }

    file_path = UPLOAD_DIR / f"{document_id}.pdf"

    file_path.write_bytes(file_content)

    try:
        # Step 1: Extract text from the PDF
        extracted_data = extract_text_from_pdf(str(file_path))

        all_chunks = []

        # Step 2: Clean and split text page by page
        for page in extracted_data["pages"]:

            cleaned_text = clean_text(page["text"])

            page_chunks = split_text_by_sections(cleaned_text)

            for chunk_index, chunk_text in enumerate(
                page_chunks,
                start=1
            ):
                all_chunks.append({
                    "chunk_id": (
                        f"{document_id}_{page['page_number']}_{chunk_index}"
                    ),
                    "text": chunk_text,
                    "document_id": document_id,
                    "filename": filename,
                    "page_number": page["page_number"]
                })

        if not all_chunks:
            raise ValueError(
                "No extractable text was found in this PDF."
            )

        # Step 3: Generate embeddings for all chunks
        texts = [chunk["text"] for chunk in all_chunks]

        embeddings = generate_embeddings(texts)

        # Step 4: Make sure the Qdrant collection exists
        create_collection()

        # Step 5: Store embeddings and metadata in Qdrant
        stored_count = store_chunks(all_chunks, embeddings)

        # Step 6: Return document processing information
        return {
            "document_id": document_id,
            "filename": filename,
            "total_pages": extracted_data["total_pages"],
            "pages_with_text": extracted_data["pages_with_text"],
            "total_chunks": len(all_chunks),
            "stored_chunks": stored_count,
            "already_exists": False,
            "chunks": all_chunks
        }

    except Exception as error:
        file_path.unlink(missing_ok=True)

        raise ValueError(
            "Unable to process this PDF document."
        ) from error

def list_stored_documents() -> list[dict]:
    """List every document stored in Qdrant with its chunk count."""

    client = get_qdrant_client()

    if not client.collection_exists(COLLECTION_NAME):
        return []

    documents = {}
    offset = None

    while True:
        points, offset = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=500,
            offset=offset,
            with_payload=["document_id", "filename"],
            with_vectors=False,
        )

        for point in points:
            document = documents.setdefault(
                point.payload["document_id"],
                {
                    "document_id": point.payload["document_id"],
                    "filename": point.payload["filename"],
                    "chunks": 0,
                },
            )
            document["chunks"] += 1

        if offset is None:
            break

    return list(documents.values())

def delete_document(document_id: str) -> int:
    """Delete a document's chunks from Qdrant and its saved PDF.

    Returns the number of chunks removed (0 if the document is unknown).
    """

    client = get_qdrant_client()

    if not client.collection_exists(COLLECTION_NAME):
        return 0

    document_filter = models.Filter(
        must=[
            models.FieldCondition(
                key="document_id",
                match=models.MatchValue(value=document_id),
            )
        ]
    )

    chunk_count = client.count(
        collection_name=COLLECTION_NAME,
        count_filter=document_filter,
        exact=True,
    ).count

    if chunk_count == 0:
        return 0

    client.delete(
        collection_name=COLLECTION_NAME,
        points_selector=models.FilterSelector(filter=document_filter),
        wait=True,
    )

    (UPLOAD_DIR / f"{document_id}.pdf").unlink(missing_ok=True)

    return chunk_count
