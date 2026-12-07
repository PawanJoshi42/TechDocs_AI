import re

def clean_text(text: str) -> str:
    """
    Clean extracted document text.
    """

    # Replace non-breaking spaces
    text = text.replace("\xa0", " ")

    # Remove excessive whitespace
    text = re.sub(r"[ \t]+", " ", text)

    # Normalize line breaks
    text = re.sub(r"\n\s*\n+", "\n\n", text)

    # Remove leading and trailing whitespace
    text = text.strip()

    return text
