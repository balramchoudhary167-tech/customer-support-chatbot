
from app.chatbot import CustomerSupportChatbot

print("Initializing Chatbot...")

chatbot = CustomerSupportChatbot()

print("\nChatbot is ready!")

questions = [
    "Where is my order?",
    "How can I cancel my order?",
    "How can I get a refund?",
    "My product is damaged"
    "When will my order arrive?",
    "What is my refund status?",
    "What is the weather today?"
]

for question in questions:

    print("\nCustomer:", question)

    result = chatbot.get_response(question)

    print("Chatbot:", result["answer"])
    print("Intent:", result.get("intent"))
    print("Similarity:", result.get("similarity"))
