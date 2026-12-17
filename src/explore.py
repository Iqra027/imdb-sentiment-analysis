"""Explore the raw IMDb CSV before cleaning."""

import re
import pandas as pd

from src.config import RAW_DATA_PATH, TEXT_COLUMN, TARGET_COLUMN


def main():
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {RAW_DATA_PATH}\n"
            "Put the Kaggle CSV in data/raw/ and name it 'IMDB Dataset.csv'."
        )

    df = pd.read_csv(RAW_DATA_PATH)

    print("\n=== DATASET OVERVIEW ===")
    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())
    print("\nData types:\n", df.dtypes)
    print("\nFirst five rows:\n", df.head())

    required = {TEXT_COLUMN, TARGET_COLUMN}
    missing_columns = required - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    print("\n=== MISSING VALUES ===")
    print(df[[TEXT_COLUMN, TARGET_COLUMN]].isna().sum())

    print("\n=== DUPLICATES ===")
    print("Duplicate review texts:", df[TEXT_COLUMN].duplicated().sum())

    print("\n=== SENTIMENT DISTRIBUTION ===")
    print(df[TARGET_COLUMN].value_counts(dropna=False))
    print("\nSentiment proportions:")
    print(df[TARGET_COLUMN].value_counts(normalize=True, dropna=False).round(3))

    word_counts = df[TEXT_COLUMN].dropna().astype(str).str.split().str.len()
    print("\n=== REVIEW LENGTH IN WORDS ===")
    print(word_counts.describe().round(2))

    html_count = df[TEXT_COLUMN].fillna("").astype(str).str.contains(
        r"<[^>]+>", regex=True
    ).sum()
    print("\nReviews containing HTML-like tags:", html_count)

    print("\n=== SAMPLE POSITIVE REVIEW ===")
    positive = df[df[TARGET_COLUMN].astype(str).str.lower() == "positive"]
    if not positive.empty:
        print(positive[TEXT_COLUMN].iloc[0][:700])

    print("\n=== SAMPLE NEGATIVE REVIEW ===")
    negative = df[df[TARGET_COLUMN].astype(str).str.lower() == "negative"]
    if not negative.empty:
        print(negative[TEXT_COLUMN].iloc[0][:700])


if __name__ == "__main__":
    main()
