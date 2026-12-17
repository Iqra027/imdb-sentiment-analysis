"""Clean the raw IMDb review dataset and save a two-column CSV."""

import html
import re
import pandas as pd

from src.config import RAW_DATA_PATH, CLEAN_DATA_PATH, TEXT_COLUMN, TARGET_COLUMN, LABELS


def clean_review(value: str) -> str:
    """Decode HTML entities, remove markup and normalize whitespace."""
    text = html.unescape(str(value))
    # Replace tags with spaces so adjacent words do not get joined accidentally.
    text = re.sub(r"<[^>]*>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def main():
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {RAW_DATA_PATH}\n"
            "Put the Kaggle CSV in data/raw/ and name it 'IMDB Dataset.csv'."
        )

    df = pd.read_csv(RAW_DATA_PATH)
    required = {TEXT_COLUMN, TARGET_COLUMN}
    missing_columns = required - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    before = len(df)
    print("Rows before cleaning:", before)

    # Remove rows where either the review or its target is missing.
    df = df.dropna(subset=[TEXT_COLUMN, TARGET_COLUMN]).copy()

    # Normalize labels and review text.
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(str).str.strip().str.lower()
    df[TEXT_COLUMN] = df[TEXT_COLUMN].map(clean_review)

    # Keep only the two expected labels; show unexpected values before dropping.
    unexpected = sorted(set(df[TARGET_COLUMN].unique()) - set(LABELS))
    if unexpected:
        print("Unexpected labels found and removed:", unexpected)
        df = df[df[TARGET_COLUMN].isin(LABELS)].copy()

    # Empty review text cannot provide useful text features.
    empty_count = df[TEXT_COLUMN].eq("").sum()
    print("Empty reviews removed:", int(empty_count))
    df = df[df[TEXT_COLUMN].ne("")].copy()

    # Check whether the same text has conflicting labels before deduplication.
    label_counts = df.groupby(TEXT_COLUMN)[TARGET_COLUMN].nunique()
    conflicting_texts = label_counts[label_counts > 1]
    print("Identical texts with conflicting labels:", len(conflicting_texts))

    if len(conflicting_texts):
        examples = conflicting_texts.index[:5].tolist()
        raise ValueError(
            "Conflicting labels for identical review text were found. "
            f"Inspect examples before deciding how to handle them: {examples}"
        )

    duplicate_count = int(df[TEXT_COLUMN].duplicated().sum())
    print("Duplicate review texts removed:", duplicate_count)
    df = df.drop_duplicates(subset=[TEXT_COLUMN], keep="first").copy()

    # Keep only the fields required for modeling.
    df = df[[TEXT_COLUMN, TARGET_COLUMN]].reset_index(drop=True)

    CLEAN_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_DATA_PATH, index=False)

    print("\n=== CLEANING SUMMARY ===")
    print("Rows before:", before)
    print("Rows after:", len(df))
    print("Rows removed:", before - len(df))
    print("Missing values:\n", df.isna().sum())
    print("Sentiment counts:\n", df[TARGET_COLUMN].value_counts())
    print("Saved cleaned data to:", CLEAN_DATA_PATH)


if __name__ == "__main__":
    main()
