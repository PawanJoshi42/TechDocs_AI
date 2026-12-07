import fitz

def extract_text_from_pdf(file_path: str) -> dict:
    """
    Extract text from every page of a PDF document.
    """

    document = fitz.open(file_path)

    pages = []

    for page_number, page in enumerate(document, start=1):

        text = page.get_text("text").strip()

        if text:
            pages.append({
                "page_number": page_number,
                "text": text
            })

    result = {
        "total_pages": len(document),
        "pages_with_text": len(pages),
        "pages": pages
    }

    document.close()

    return result
