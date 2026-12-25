# AI-Powered Customer Support Chatbot

A retrieval-based AI chatbot that understands customer
questions and retrieves relevant responses using semantic
similarity. Built with Python, Sentence Transformers,
FastAPI, and Docker.

## Features

- Semantic search using all-MiniLM-L6-v2
- Cosine similarity and intent-based response selection
- Fallback responses for unrelated questions
- Damaged-product and refund policy handling
- Embedding caching for faster startup
- Interactive web-based chat interface
- REST API with FastAPI
- CPU-only Docker support

## Tech Stack

Python, Pandas, NumPy, Scikit-learn, PyTorch,
Sentence Transformers, FastAPI, HTML, CSS, JavaScript, Docker

## Dataset

The project uses the Bitext Customer Support dataset,
containing 26,872 question-answer pairs.

Source: https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset

Dataset license: CDLA-Sharing-1.0

The dataset and generated embeddings are not included in
this repository. Download the original CSV and place it
inside the data/ directory.

## Run Locally

Install dependencies:

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Prepare the dataset:

```powershell
python clean_data.py
```

Start the server:

```powershell
python -m uvicorn app.main:app --reload
```

Chat interface: http://127.0.0.1:8000/ui

API documentation: http://127.0.0.1:8000/docs

## Run with Docker

Prepare the dataset before building.

```powershell
docker build -t customer-support-chatbot:cpu .
docker run -p 127.0.0.1:8001:8000 customer-support-chatbot:cpu
```

Open http://127.0.0.1:8001/ui

## API Example

POST /chat

```json
{
  "question": "How can I get a refund?"
}
```

## Limitations

This is an educational customer support demonstration.
It retrieves existing dataset responses and does not
access real customer orders or process actual refunds.
The current model is primarily designed for English.

## Author

Balram Patidar