
from fastapi import FastAPI
from app.chatbot import CustomerSupportChatbot
from app.schemas import ChatRequest, ChatResponse
from pathlib import Path
from fastapi.responses import FileResponse


# FastAPI application
app = FastAPI(
    title="Customer Support AI Chatbot",
    description="AI-powered Customer Support API",
    version="1.0.0"
)


# Initialize chatbot
chatbot = CustomerSupportChatbot()


# Home endpoint
@app.get("/")
def home():
    return {
        "message": "Customer Support AI Chatbot API is running!"
    }


# Chat endpoint
@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):

    result = chatbot.get_response(request.question)

    return result

@app.get("/ui", include_in_schema=False)
def chat_interface():
    return FileResponse(
        Path(__file__).resolve().parent.parent / "frontend.html"
    )
