
import pandas as pd

df = pd.read_csv("cleaned_customer_support.csv")

print("Available tracking-related intents:\n")

mask = df["intent"].astype(str).str.contains(
    "track|delivery|shipping",
    case=False,
    na=False
)

print(
    df.loc[mask, "intent"]
    .value_counts()
    .to_string()
)

print("\nSample tracking questions:\n")

for intent in df.loc[mask, "intent"].drop_duplicates():
    print(f"\nIntent: {intent}")

    samples = df.loc[
        df["intent"] == intent, "instruction"
    ].head(3)

    for question in samples:
        print("-", question)
