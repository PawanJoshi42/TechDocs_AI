from app.generation.llm import generate_response

prompt = """
Explain what Retrieval-Augmented Generation (RAG) is
in simple language. Give one practical example.
"""

print("\n--- Sending Request to Groq ---")

try:
    response = generate_response(prompt)

    print("\n--- Groq Response ---")
    print(response)

except Exception as error:
    print("\nGroq API Error:", error)
    raise

