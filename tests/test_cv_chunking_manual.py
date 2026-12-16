from app.ingestion.loader import extract_text_from_pdf
from app.ingestion.text_cleaner import clean_text
from app.ingestion.chunker import split_text_into_chunks

PDF_PATH = "data/uploads/90e195fa61a64b0b9adf0ff58d898733.pdf"

document = extract_text_from_pdf(PDF_PATH)

print("\n========== CV CHUNKING TEST ==========")

all_chunks = []

for page in document["pages"]:
    cleaned_text = clean_text(page["text"])

    chunks = split_text_into_chunks(
        text=cleaned_text,
        chunk_size=800,
        overlap=150
    )

    for chunk in chunks:
        all_chunks.append({
            "page_number": page["page_number"],
            "text": chunk
        })

print(f"Total chunks: {len(all_chunks)}")

for index, chunk in enumerate(all_chunks, start=1):
    print(f"\n--- Chunk {index} ---")
    print(f"Page: {chunk['page_number']}")
    print(f"Characters: {len(chunk['text'])}")
    print(chunk["text"])
