from pathlib import Path
from uuid import uuid4
from app.ingestion.loader import extract_text_from_pdf
from app.ingestion.text_cleaner import clean_text
from app.ingestion.chunker import split_text_into_chunks
from app.ingestion.embedder import generate_embeddings
from app.retrieval.vector_store import create_collection, store_chunks


BASE_DIR = Path(__file__).resolve().parents[2]
UPLOAD_DIR = BASE_DIR / "data" / "uploads"


def process_uploaded_pdf(filename: str, file_content: bytes) -> dict:
    """
    Upload a PDF, extract and clean its text, create chunks,
    generate embeddings, and store them in Qdrant.
    """

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    unique_filename = f"{uuid4().hex}.pdf"
    file_path = UPLOAD_DIR / unique_filename

    document_id = unique_filename.replace(".pdf", "")

    file_path.write_bytes(file_content)

    try:
        # Step 1: Extract text from the PDF
        extracted_data = extract_text_from_pdf(str(file_path))

        all_chunks = []

        # Step 2: Clean and split text page by page
        for page in extracted_data["pages"]:

            cleaned_text = clean_text(page["text"])

            page_chunks = split_text_into_chunks(cleaned_text)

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
            "chunks": all_chunks
        }

    except Exception as error:
        file_path.unlink(missing_ok=True)

        raise ValueError(
            "Unable to process this PDF document."
        ) from error
