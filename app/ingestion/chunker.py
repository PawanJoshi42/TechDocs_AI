def split_text_into_chunks(
    text: str,
    chunk_size: int = 800,
    overlap: int = 150
) -> list[str]:
    """
    Split text into chunks while preserving line boundaries
    and avoiding broken words.
    """

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Overlap must be non-negative and smaller than chunk size."
        )

    if not text or not text.strip():
        return []

    # Convert the document into non-empty lines.
    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    # Split exceptionally long lines at word boundaries.
    units = []

    for line in lines:
        if len(line) <= chunk_size:
            units.append(line)
            continue

        words = line.split()
        current_line = ""

        for word in words:
            candidate = f"{current_line} {word}".strip()

            if len(candidate) > chunk_size and current_line:
                units.append(current_line)
                current_line = word
            else:
                current_line = candidate

        if current_line:
            units.append(current_line)

    chunks = []
    current_units = []
    current_length = 0

    for unit in units:
        additional_length = len(unit) + (1 if current_units else 0)

        if current_length + additional_length > chunk_size:
            chunks.append("\n".join(current_units))

            # Preserve a small amount of context from the previous chunk.
            overlap_units = []
            overlap_length = 0

            for previous_unit in reversed(current_units):
                required_length = len(previous_unit) + (
                    1 if overlap_units else 0
                )

                if overlap_length + required_length > overlap:
                    break

                overlap_units.insert(0, previous_unit)
                overlap_length += required_length

            current_units = overlap_units
            current_length = overlap_length

        additional_length = len(unit) + (1 if current_units else 0)
        current_units.append(unit)
        current_length += additional_length

    if current_units:
        chunks.append("\n".join(current_units))

    return chunks

def is_heading(line: str) -> bool:
    letters = [c for c in line if c.isalpha()]
    return len(letters) >= 5 and line == line.upper() and len(line) <= 60


def split_text_by_sections(
    text: str,
    chunk_size: int = 400,
    overlap: int = 60,
) -> list[str]:
    """Split text at headings, then chunk each section separately."""
    sections = []
    heading, body = "", []

    for line in (l.strip() for l in text.splitlines()):
        if not line:
            continue

        if is_heading(line):
            if body:
                sections.append((heading, "\n".join(body)))
            heading, body = line, []
        else:
            body.append(line)

    if body:
        sections.append((heading, "\n".join(body)))

    chunks = []
    for heading, body in sections:
        for piece in split_text_into_chunks(body, chunk_size, overlap):
            chunks.append(f"{heading}\n{piece}" if heading else piece)

    return chunks
