
import re
import sys
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# ==========================================
# 1. LOAD DATASET
# ==========================================

DATASET_PATH = "cleaned_customer_support.csv"

try:
    df = pd.read_csv(DATASET_PATH)
except FileNotFoundError:
    print(f"Error: {DATASET_PATH} nahi mili.")
    print("Check karo ki file project folder mein hai.")
    sys.exit(1)
except Exception as error:
    print("Dataset load error:", error)
    sys.exit(1)

required_columns = [
    "instruction",
    "response",
    "category",
    "intent"
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    print("Dataset mein columns missing hain:", missing_columns)
    sys.exit(1)

df = df.dropna(
    subset=["instruction", "response", "intent"]
).reset_index(drop=True)

if df.empty:
    print("Error: Dataset mein usable data nahi hai.")
    sys.exit(1)

df["instruction"] = df["instruction"].astype(str)
df["response"] = df["response"].astype(str)
df["intent"] = df["intent"].astype(str).str.strip()

questions = df["instruction"].tolist()
intents = df["intent"].tolist()


# ==========================================
# 2. LOAD AI MODEL
# ==========================================

print("Loading AI model...")

try:
    model = SentenceTransformer("all-MiniLM-L6-v2")
except Exception as error:
    print("Model load error:", error)
    print("Internet connection aur model availability check karo.")
    sys.exit(1)


# ==========================================
# 3. CREATE QUESTION EMBEDDINGS
# ==========================================

print("Creating question embeddings...")

try:
    question_embeddings = model.encode(
        questions,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )
except Exception as error:
    print("Embedding error:", error)
    sys.exit(1)


# ==========================================
# 4. PREPARE REFUND POLICY DATA
# ==========================================

policy_rows = df[
    df["intent"].str.lower() == "check_refund_policy"
].reset_index(drop=True)

policy_responses = policy_rows["response"].tolist()

policy_embeddings = None

if not policy_rows.empty:
    print("Creating refund policy embeddings...")

    policy_embeddings = model.encode(
        policy_responses,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )


# ==========================================
# 5. SETTINGS
# ==========================================

SIMILARITY_THRESHOLD = 0.55
DIRECT_MATCH_THRESHOLD = 0.80
TOP_K = 10


# ==========================================
# 6. QUESTION CLASSIFICATION HELPERS
# ==========================================

def contains_damage_keyword(text):
    words = re.findall(r"[a-z]+", text.lower())

    damage_words = {
        "damage", "damaged", "defect", "defective",
        "broken", "cracked", "scratched"
    }

    return bool(damage_words.intersection(words))


def get_intent_vote(scores):
    top_indices = scores.argsort()[-TOP_K:][::-1]
    votes = {}

    for index in top_indices:
        intent = intents[index]
        score = max(float(scores[index]), 0.0)

        votes[intent] = votes.get(intent, 0.0) + score ** 2

    if not votes:
        return intents[int(scores.argmax())], top_indices

    return max(votes, key=votes.get), top_indices


def get_special_intent(question):
    """
    Common tracking questions ko dataset ke correct
    intent ki taraf route karne mein madad karta hai.
    """
    text = question.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    tracking_phrases = [
        "track my order",
        "track my package",
        "track my parcel",
        "tracking my order",
        "where is my order",
        "where is my package",
        "where is my parcel",
        "where s my order",
        "order tracking",
        "track order",
        "tracking number",
        "track my shipment",
        "where is my shipment"
    ]

    delivery_time_phrases = [
        "when will",
        "when can",
        "when should",
        "when is",
        "when does",
        "when my package arrive",
        "when my order arrive",
        "when my parcel arrive",
        "how long",
        "delivery date",
        "expected delivery",
        "eta",
        "arrival time",
        "arrive"
    ]

    refund_status_phrases = [
        "refund status",
        "status of my refund",
        "track my refund",
        "track refund",
        "refund update",
        "refund updates"
    ]

    # Refund status
    if any(phrase in text for phrase in refund_status_phrases):
        return "track_refund"

    # Explicit delivery-time questions take priority
    if any(phrase in text for phrase in delivery_time_phrases):
        return "delivery_period"

    # Explicit order-tracking questions
    if any(phrase in text for phrase in tracking_phrases):
        return "track_order"

    return None


# ==========================================
# 7. START CHATBOT
# ==========================================

print("\n" + "=" * 55)
print("CUSTOMER SUPPORT CHATBOT")
print("=" * 55)
print("Order tracking | Refund | Delivery | Cancellation")
print("Type 'exit' or 'quit' to stop.")
print("=" * 55)


while True:

    try:
        user_question = input("\nYou: ").strip()

    except (KeyboardInterrupt, EOFError):
        print("\nChatbot: Goodbye!")
        break

    if user_question.lower() in {"exit", "quit"}:
        print("Chatbot: Goodbye!")
        break

    if not user_question:
        print("Chatbot: Please enter a question.")
        continue

    try:
        # Encode user question
        query_embedding = model.encode(
            [user_question],
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        # Compare with dataset questions
        scores = cosine_similarity(
            query_embedding,
            question_embeddings
        )[0]

        best_index = int(scores.argmax())
        best_score = float(scores[best_index])

        # Show top matches
        print("\nTop matching questions:")

        top_indices = scores.argsort()[-3:][::-1]

        for rank, index in enumerate(top_indices, start=1):
            print(
                f"{rank}. {questions[index]} "
                f"(Similarity: {scores[index]:.3f})"
            )

        # --------------------------------------
        # SPECIAL INTENT ROUTING
        # --------------------------------------

        special_intent = get_special_intent(user_question)

        if special_intent is not None:
            matching_indices = [
                i for i, intent in enumerate(intents)
                if intent.lower() == special_intent
            ]

            if matching_indices:
                selected_index = max(
                    matching_indices,
                    key=lambda i: scores[i]
                )
            else:
                selected_index = best_index

        else:
            # Reject unrelated questions
            if best_score < SIMILARITY_THRESHOLD:
                print(
                    "\nChatbot: Sorry, mujhe is question ka "
                    "relevant answer nahi mila."
                )
                print(
                    "Please question ko dobara likho ya "
                    "customer support se contact karo."
                )
                continue

            # Strong match: use direct result
            if best_score >= DIRECT_MATCH_THRESHOLD:
                selected_index = best_index

            else:
                # Use weighted intent voting
                predicted_intent, candidate_indices = (
                    get_intent_vote(scores)
                )

                same_intent_indices = [
                    int(i)
                    for i in candidate_indices
                    if intents[i] == predicted_intent
                ]

                if same_intent_indices:
                    selected_index = max(
                        same_intent_indices,
                        key=lambda i: scores[i]
                    )
                else:
                    selected_index = best_index

        # --------------------------------------
        # DAMAGED PRODUCT HANDLING
        # --------------------------------------

        if (
            contains_damage_keyword(user_question)
            and policy_embeddings is not None
            and len(policy_responses) > 0
        ):
            policy_scores = cosine_similarity(
                query_embedding,
                policy_embeddings
            )[0]

            policy_index = int(policy_scores.argmax())

            print("\nPredicted intent: check_refund_policy")
            print("\nChatbot:", policy_responses[policy_index])
            print(
                "\nNote: Ye general dataset information hai. "
                "Actual refund eligibility confirm nahi hoti."
            )
            continue

        # --------------------------------------
        # DISPLAY ANSWER
        # --------------------------------------

        print("\nPredicted intent:", intents[selected_index])
        print("Matched question:", questions[selected_index])
        print("Similarity:", round(float(scores[selected_index]), 3))
        print("\nChatbot:", df.iloc[selected_index]["response"])

    except Exception as error:
        print("\nQuestion process karte waqt error aaya:", error)
        print("Dobara try karo.")
