
from pydantic import BaseModel
from typing import Optional


# Customer se aane wala question
class ChatRequest(BaseModel):
    question: str


# Similarity matching result
class TopMatch(BaseModel):
    question: str
    similarity: float


# Chatbot ka response
class ChatResponse(BaseModel):
    success: bool
    answer: str

    intent: Optional[str] = None
    matched_question: Optional[str] = None
    similarity: Optional[float] = None
    note: Optional[str] = None

    top_matches: Optional[list[TopMatch]] = None
