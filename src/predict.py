"""Load the saved best pipeline and predict sentiment for new reviews."""

import joblib
from src.config import MODELS_DIR


def main():
    model_path = MODELS_DIR / "best_sentiment_pipeline.joblib"
    if not model_path.exists():
        raise FileNotFoundError(
            "Saved model not found. Run: python -m src.train"
        )

    model = joblib.load(model_path)

    # Replace or add your own original review texts here.
    new_reviews = [
        "The story was moving and the actors delivered wonderful performances.",
        "The film was dull, poorly written, and painfully long.",
        "Some scenes were entertaining, but the ending was disappointing.",
    ]

    predictions = model.predict(new_reviews)

    print("=== SENTIMENT PREDICTIONS ===")
    for review, prediction in zip(new_reviews, predictions):
        print(f"\nReview: {review}")
        print(f"Predicted sentiment: {prediction}")


if __name__ == "__main__":
    main()
