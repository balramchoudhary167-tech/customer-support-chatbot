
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

THRESHOLD = 0.55

for question in test_questions:
    query_embedding = model.encode(
        [question],
        convert_to_numpy=True
    )

    scores = cosine_similarity(
        query_embedding,
        embeddings
    )[0]

    best_index = scores.argmax()
    best_score = float(scores[best_index])
    row = df.iloc[best_index]

    print("\n" + "=" * 50)
    print("Question:", question)
    print("Best match:", row["instruction"])
    print("Similarity:", round(best_score, 3))

    if best_score >= THRESHOLD:
        print("Predicted intent:", row["intent"])
        print("Predicted category:", row["category"])
        print("Decision: ACCEPT")
    else:
        print("Decision: REJECT - low similarity")
