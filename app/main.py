from fastapi import FastAPI
from pydantic import BaseModel, Field

from app.config import settings
from app.services.llm_service import generate_answer

app = FastAPI(title=settings.app_name)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=5000)


class ChatResponse(BaseModel):
    question: str
    answer: str


@app.get("/")
def root():
    return {
        "message": "GenAI RAG API is running",
        "environment": settings.app_env,
    }


@app.get("/health")
def health_check():
    return {"status": "healthy"}



@app.post("/api/v1/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    # Generate the answer using the LLM service
    answer = generate_answer(request.question)

    # Return the question and generated answer
    return ChatResponse(
        question=request.question,
        answer=answer,
    )