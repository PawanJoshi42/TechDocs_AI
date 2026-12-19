import re
from fastapi import APIRouter, UploadFile, File, HTTPException
from app.services.document_service import process_uploaded_pdf
from app.services.document_service import (
    list_stored_documents,
    process_uploaded_pdf,
    delete_document
)

router = APIRouter()

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

@router.get("")
def get_documents():
    return {"documents": list_stored_documents()}

@router.post("/upload")
async def upload_document(file: UploadFile = File(...)):

    # Check file extension
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed."
        )

    # Read at most 10 MB + 1 byte
    file_content = await file.read(MAX_FILE_SIZE + 1)

    # Check whether the file is empty
    if not file_content:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty."
        )

    # Check file size
    if len(file_content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File size exceeds the 10 MB limit."
        )

    try:
        result = process_uploaded_pdf(
            filename=file.filename,
            file_content=file_content
        )

        if result["already_exists"]:
            message = "This PDF is already stored. Nothing was added."
        else:
            message = "PDF uploaded and processed successfully."

        return {
            "message": message,
            "document": result
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    finally:
        await file.close()

@router.delete("/{document_id}")
def remove_document(document_id: str):

    # The ID is used in a file path, so only allow safe characters.
    if not re.fullmatch(r"[A-Za-z0-9_-]+", document_id):
        raise HTTPException(status_code=400, detail="Invalid document ID.")

    deleted_chunks = delete_document(document_id)

    if deleted_chunks == 0:
        raise HTTPException(status_code=404, detail="Document not found.")

    return {
        "message": "Document deleted.",
        "document_id": document_id,
        "deleted_chunks": deleted_chunks,
    }
