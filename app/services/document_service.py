from pathlib import Path
from uuid import uuid4
from app.ingestion.loader import extract_text_from_pdf
from app.ingestion.text_cleaner import clean_text
from app.ingestion.chunker import split_text_into_chunks


BASE_DIR = Path(__file__).resolve().parents[2]

UPLOAD_DIR = BASE_DIR / "data" / "uploads"


def process_uploaded_pdf(filename: str, file_content: bytes) -> dict:

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    unique_filename = f"{uuid4().hex}.pdf"

    file_path = UPLOAD_DIR / unique_filename

    file_path.write_bytes(file_content)

    try:

        extracted_data = extract_text_from_pdf(str(file_path))

        all_chunks = []

        for page in extracted_data["pages"]:

            # Clean extracted page text
            cleaned_text = clean_text(page["text"])

            # Split cleaned page text into chunks
            page_chunks = split_text_into_chunks(cleaned_text)

            for chunk_index, chunk_text in enumerate(
                page_chunks,
                start=1
            ):

                all_chunks.append({
                    "chunk_id": f"{unique_filename}_{page['page_number']}_{chunk_index}",
                    "text": chunk_text,
                    "page_number": page["page_number"]
                })

        return {
            "document_id": unique_filename.replace(".pdf", ""),
            "filename": filename,
            "total_pages": extracted_data["total_pages"],
            "pages_with_text": extracted_data["pages_with_text"],
            "total_chunks": len(all_chunks),
            "chunks": all_chunks
        }

    except Exception as error:

        file_path.unlink(missing_ok=True)

        raise ValueError(
            "Unable to process this PDF document."
        ) from error
