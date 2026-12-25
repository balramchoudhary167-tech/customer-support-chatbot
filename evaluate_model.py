
import sys
import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)
from sklearn.metrics.pairwise import cosine_similarity


# ==========================================
# 1. LOAD DATASET
# ==========================================

DATASET_PATH = "cleaned_customer_support.csv"
MODEL_NAME = "all-MiniLM-L6-v2"
TEST_SIZE = 0.20
RANDOM_STATE = 42
TOP_K = 5

try:
    df = pd.read_csv(DATASET_PATH)
except FileNotFoundError:
    print(f"ERROR: {DATASET_PATH} file nahi mili.")
    print("Script ko project folder se run karo.")
    sys.exit(1)

required_columns = ["instruction", "intent"]

missing = [c for c in required_columns if c not in df.columns]

if missing:
    print("Required columns missing:", missing)
    sys.exit(1)

df = df.dropna(subset=required_columns).copy()

df["instruction"] = df["instruction"].astype(str).str.strip()
df["intent"] = df["intent"].astype(str).str.strip()

df = df[
    (df["instruction"] != "") &
    (df["intent"] != "")
].reset_index(drop=True)

# Har intent mein kam-se-kam 2 examples hone chahiye.
intent_counts = df["intent"].value_counts()
valid_intents = intent_counts[intent_counts >= 2].index

removed_intents = set(intent_counts.index) - set(valid_intents)

if removed_intents:
    print("Warning: Bahut kam examples wale intents skip honge:")
    print(sorted(removed_intents))

df = df[df["intent"].isin(valid_intents)].reset_index(drop=True)

if df.empty or df["intent"].nunique() < 2:
    print("ERROR: Evaluation ke liye enough intents nahi hain.")
    sys.exit(1)

print("\nDataset loaded successfully.")
print("Total usable examples:", len(df))
print("Total intents:", df["intent"].nunique())


# ==========================================
# 2. SPLIT TRAIN AND TEST DATA
# ==========================================

try:
    train_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["intent"]
    )
except ValueError as error:
    print("Dataset split nahi ho paya:", error)
    print("Har intent mein sufficient examples check karo.")
    sys.exit(1)

train_df = train_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

print("\nTrain examples:", len(train_df))
print("Test examples:", len(test_df))


# ==========================================
# 3. LOAD MODEL
# ==========================================

print("\nLoading sentence-transformer model...")

try:
    model = SentenceTransformer(MODEL_NAME)
except Exception as error:
    print("Model loading error:", error)
    sys.exit(1)


# ==========================================
# 4. CREATE TRAIN AND TEST EMBEDDINGS
# ==========================================

print("\nEncoding training questions...")

train_embeddings = model.encode(
    train_df["instruction"].tolist(),
    convert_to_numpy=True,
    normalize_embeddings=True,
    show_progress_bar=True
)

print("\nEncoding test questions...")

test_embeddings = model.encode(
    test_df["instruction"].tolist(),
    convert_to_numpy=True,
    normalize_embeddings=True,
    show_progress_bar=True
)


# ==========================================
# 5. PREDICT INTENTS
# ==========================================

y_true = test_df["intent"].tolist()
y_pred = []

train_intents = train_df["intent"].tolist()

print("\nEvaluating test questions...")

for i, query_embedding in enumerate(test_embeddings):

    # Test question sirf training examples se compare hoga.
    similarities = cosine_similarity(
        query_embedding.reshape(1, -1),
        train_embeddings
    )[0]

    top_indices = np.argsort(similarities)[::-1][:TOP_K]

    # Weighted voting: similar questions ko zyada weight.
    votes = {}

    for index in top_indices:
        intent = train_intents[index]
        score = max(float(similarities[index]), 0.0)

        votes[intent] = votes.get(intent, 0.0) + score ** 2

    predicted_intent = max(votes, key=votes.get)
    y_pred.append(predicted_intent)

    if (i + 1) % 500 == 0:
        print(f"Evaluated {i + 1}/{len(test_embeddings)} questions")


# ==========================================
# 6. CALCULATE METRICS
# ==========================================

accuracy = accuracy_score(y_true, y_pred)

precision = precision_score(
    y_true,
    y_pred,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_true,
    y_pred,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    y_true,
    y_pred,
    average="weighted",
    zero_division=0
)

print("\n" + "=" * 55)
print("CUSTOMER SUPPORT CHATBOT EVALUATION")
print("=" * 55)

print(f"Accuracy          : {accuracy:.4f} ({accuracy * 100:.2f}%)")
print(f"Weighted Precision: {precision:.4f} ({precision * 100:.2f}%)")
print(f"Weighted Recall   : {recall:.4f} ({recall * 100:.2f}%)")
print(f"Weighted F1-score : {f1:.4f} ({f1 * 100:.2f}%)")


# ==========================================
# 7. CLASSIFICATION REPORT
# ==========================================

print("\nClassification Report:\n")

report_text = classification_report(
    y_true,
    y_pred,
    zero_division=0
)

print(report_text)

with open(
    "classification_report.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(report_text)


# ==========================================
# 8. CONFUSION MATRIX
# ==========================================

labels = sorted(set(y_true) | set(y_pred))

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=labels
)

cm_df = pd.DataFrame(
    cm,
    index=labels,
    columns=labels
)

cm_df.index.name = "Actual intent"
cm_df.columns.name = "Predicted intent"

cm_df.to_csv("confusion_matrix.csv", encoding="utf-8-sig")

print("\nConfusion matrix saved to: confusion_matrix.csv")
print("Classification report saved to: classification_report.txt")


# ==========================================
# 9. SAVE INDIVIDUAL PREDICTIONS
# ==========================================

results_df = test_df.copy()
results_df["predicted_intent"] = y_pred
results_df["correct"] = (
    results_df["intent"] == results_df["predicted_intent"]
)

results_df.to_csv(
    "evaluation_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

print("Individual predictions saved to: evaluation_predictions.csv")


# ==========================================
# 10. OPTIONAL CONFUSION MATRIX HEATMAP
# ==========================================

try:
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    fig_size = max(12, len(labels) * 0.55)

    fig, ax = plt.subplots(figsize=(fig_size, fig_size))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=labels
    )

    display.plot(
        ax=ax,
        xticks_rotation=90,
        colorbar=False,
        values_format="d"
    )

    ax.set_title("Customer Support Chatbot - Confusion Matrix")
    fig.tight_layout()

    fig.savefig(
        "confusion_matrix.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Confusion matrix image saved to: confusion_matrix.png")

except ImportError:
    print(
        "\nMatplotlib installed nahi hai. "
        "Image banane ke liye: pip install matplotlib"
    )

print("\nEvaluation complete!")
