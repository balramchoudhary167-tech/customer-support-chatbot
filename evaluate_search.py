
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

df = pd.read_csv("cleaned_customer_support.csv")

print("Loading model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

questions = df["instruction"].fillna("").tolist()

print("Creating embeddings...")
embeddings = model.encode(
    questions,
    show_progress_bar=True,
    convert_to_numpy=True
)

test_questions = [
    "I want to cancel my order",
    "How can I get a refund?",
    "How can I track my package?",
    "I received a damaged product",
    "What is the weather today?"
]

for question in test_questions:
    query_embedding = model.encode(
        [question],
        convert_to_numpy=True
    )

    scores = cosine_similarity(
        query_embedding,
        embeddings
    )[0]

    top_indices = scores.argsort()[-3:][::-1]

    print("\n" + "=" * 60)
    print("TEST QUESTION:", question)

    for index in top_indices:
        row = df.iloc[index]

        print(f"\nSimilarity: {scores[index]:.3f}")
        print("Matched question:", row["instruction"])
        print("Category:", row["category"])
        print("Intent:", row["intent"])
