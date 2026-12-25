
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

df = pd.read_csv("cleaned_customer_support.csv")
df = df.dropna(subset=["instruction", "response"]).reset_index(drop=True)

questions = df["instruction"].astype(str).tolist()

print("Loading model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

print("Creating embeddings...")
embeddings = model.encode(
    questions,
    convert_to_numpy=True,
    normalize_embeddings=True,
    show_progress_bar=True
)

test_questions = [
    "How can I track my package?",
    "Where is my order?",
    "When will my package arrive?",
    "How can I check my refund status?"
]

for query in test_questions:
    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    scores = cosine_similarity(query_embedding, embeddings)[0]
    top_indices = scores.argsort()[-5:][::-1]

    print("\n" + "=" * 60)
    print("User question:", query)
    print("=" * 60)

    for index in top_indices:
        print(
            f"Intent: {df.iloc[index]['intent']}\n"
            f"Question: {questions[index]}\n"
            f"Similarity: {scores[index]:.3f}\n"
        )

