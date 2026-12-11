from functools import lru_cache
from groq import Groq
from app.core.config import settings

@lru_cache(maxsize=1)
def get_groq_client():
    """
    Create and reuse the Groq API client.
    """

    if not settings.GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY is not configured.")

    return Groq(api_key=settings.GROQ_API_KEY)


def generate_response(prompt: str) -> str:
    """
    Send a prompt to Groq and return the generated response.
    """

    if not prompt or not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    client = get_groq_client()

    completion = client.chat.completions.create(
        model=settings.GROQ_MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2,
        max_completion_tokens=1024
    )

    response = completion.choices[0].message.content

    if not response:
        raise ValueError("The LLM returned an empty response.")

    return response.strip()
