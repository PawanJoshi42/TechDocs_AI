from app.ingestion.chunker import split_text_into_chunks

sample_text = """
PROFESSIONAL SUMMARY
Software developer with experience in Python and AI.

TECHNICAL SKILLS
Programming: Python, JavaScript, HTML, CSS
AI/ML: Machine Learning, Deep Learning, NLP, TensorFlow.

PROJECTS
AI Resume Analyzer
Developed an AI-powered application using Python and FastAPI.

AGRO-CURE
Built a plant disease classification system using TensorFlow and Flask.
"""

chunks = split_text_into_chunks(
    text=sample_text,
    chunk_size=150,
    overlap=40
)

print("\n========== CHUNKER TEST ==========")
print(f"Total chunks: {len(chunks)}")

for index, chunk in enumerate(chunks, start=1):
    print(f"\n--- Chunk {index} ---")
    print(f"Characters: {len(chunk)}")
    print(chunk)
