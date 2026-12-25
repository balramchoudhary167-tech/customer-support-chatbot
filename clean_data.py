
import pandas as pd
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent

# Dataset path
DATASET_PATH = (
    BASE_DIR / "data" /
    "Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"
)

# Output path
OUTPUT_PATH = BASE_DIR / "cleaned_customer_support.csv"

# Load dataset
df = pd.read_csv(DATASET_PATH)

print("Original dataset:", df.shape)

# Required columns
required_columns = [
    "instruction",
    "response",
    "category",
    "intent"
]

# Check columns
missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

# Keep useful columns
df = df[required_columns].copy()

# Remove duplicates
df = df.drop_duplicates()

# Remove missing questions and responses
df = df.dropna(
    subset=["instruction", "response"]
)

# Clean text
for col in required_columns:
    df[col] = df[col].astype(str).str.strip()

# Remove empty questions and responses
df = df.loc[
    (df["instruction"] != "") &
    (df["response"] != "")
].copy()

# Save cleaned dataset
df.to_csv(OUTPUT_PATH, index=False)

print("Cleaned dataset:", df.shape)
print("\nMissing values:")
print(df.isnull().sum())

print("\nSample questions:")
print(df["instruction"].head())

print("\nSaved:", OUTPUT_PATH)


