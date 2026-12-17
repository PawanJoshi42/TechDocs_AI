from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.services.chat_service import answer_question

router = APIRouter()


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    document_id: str | None = None


class Source(BaseModel):
    document_id: str
    filename: str
    page_number: int
    chunk_id: str
    rerank_score: float
    preview: str

class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    try:
        return answer_question(
            query=request.question,
            document_id=request.document_id,
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))