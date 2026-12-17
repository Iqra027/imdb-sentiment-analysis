"""Train, compare, evaluate and save the best IMDb sentiment model."""

import json
import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.config import (
    CLEAN_DATA_PATH, RESULTS_DIR, MODELS_DIR, RANDOM_STATE,
    TEST_SIZE, VALIDATION_SIZE_FROM_TRAIN, TEXT_COLUMN, TARGET_COLUMN, LABELS
)


def make_pipeline(model_name: str, ngram_range=(1, 2)) -> Pipeline:
    """Create a fresh TF-IDF + classifier pipeline."""
    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        ngram_range=ngram_range,
        min_df=2,
        max_df=0.98,
        # Deliberately do not remove English stopwords: retain 'not', 'never', etc.
    )

    if model_name == "Logistic Regression":
        classifier = LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
        )
    elif model_name == "Multinomial Naive Bayes":
        classifier = MultinomialNB(alpha=1.0)
    elif model_name == "Linear SVM":
        classifier = LinearSVC(random_state=RANDOM_STATE)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    return Pipeline([("tfidf", vectorizer), ("classifier", classifier)])


def metric_row(y_true, y_pred, model_name):
    return {
        "model": model_name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "recall_macro": recall_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "f1_macro": f1_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "f1_positive": f1_score(
            y_true, y_pred, pos_label="positive", zero_division=0
        ),
        "f1_negative": f1_score(
            y_true, y_pred, pos_label="negative", zero_division=0
        ),
    }


def main():
    if not CLEAN_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Clean dataset not found: {CLEAN_DATA_PATH}\n"
            "Run: python -m src.data_processing"
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CLEAN_DATA_PATH)
    X = df[TEXT_COLUMN].astype(str)
    y = df[TARGET_COLUMN].astype(str)

    print("Dataset rows:", len(df))
    print("Labels:\n", y.value_counts())

    # First hold out the test set. It is not used for model selection.
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # Split the remaining data into training and validation partitions.
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val,
        test_size=VALIDATION_SIZE_FROM_TRAIN,
        random_state=RANDOM_STATE,
        stratify=y_train_val,
    )

    print("\nSplit sizes:")
    print("Train:", len(X_train))
    print("Validation:", len(X_val))
    print("Test:", len(X_test))

    model_names = [
        "Logistic Regression",
        "Multinomial Naive Bayes",
        "Linear SVM",
    ]

    fitted_models = {}
    validation_rows = []

    print("\n=== MODEL COMPARISON ON VALIDATION DATA ===")
    for name in model_names:
        print(f"Training {name}...")
        pipeline = make_pipeline(name, ngram_range=(1, 2))
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_val)

        fitted_models[name] = pipeline
        validation_rows.append(metric_row(y_val, predictions, name))

    validation_table = pd.DataFrame(validation_rows).sort_values(
        "f1_macro", ascending=False
    )
    validation_table.to_csv(RESULTS_DIR / "validation_model_comparison.csv", index=False)
    print(validation_table.to_string(index=False))

    # Preprocessing experiment: unigrams only vs unigrams + bigrams.
    print("\n=== PREPROCESSING COMPARISON (LOGISTIC REGRESSION) ===")
    preprocessing_rows = []
    for label, ngrams in [
        ("Unigrams only", (1, 1)),
        ("Unigrams + bigrams", (1, 2)),
    ]:
        experiment = make_pipeline("Logistic Regression", ngram_range=ngrams)
        experiment.fit(X_train, y_train)
        pred = experiment.predict(X_val)
        row = metric_row(y_val, pred, label)
        row["ngram_range"] = str(ngrams)
        preprocessing_rows.append(row)

    preprocessing_table = pd.DataFrame(preprocessing_rows)
    preprocessing_table.to_csv(
        RESULTS_DIR / "preprocessing_comparison.csv", index=False
    )
    print(preprocessing_table.to_string(index=False))

    # Choose using validation macro F1 only; do not inspect test results for selection.
    best_name = validation_table.iloc[0]["model"]
    print("\nSelected by validation macro F1:", best_name)

    # Refit every approach on all development data (train + validation), then
    # evaluate each once on the same untouched test set for a fair final table.
    test_rows = []
    final_pipelines = {}
    for name in model_names:
        final_pipeline = make_pipeline(name, ngram_range=(1, 2))
        final_pipeline.fit(X_train_val, y_train_val)
        final_pred = final_pipeline.predict(X_test)
        test_rows.append(metric_row(y_test, final_pred, name))
        final_pipelines[name] = final_pipeline

    test_comparison = pd.DataFrame(test_rows).sort_values(
        "f1_macro", ascending=False
    )
    test_comparison.to_csv(RESULTS_DIR / "test_model_comparison.csv", index=False)
    print("\n=== ALL MODELS ON THE HELD-OUT TEST SET ===")
    print(test_comparison.to_string(index=False))

    best_pipeline = final_pipelines[best_name]
    test_predictions = best_pipeline.predict(X_test)
    test_metrics = metric_row(y_test, test_predictions, best_name)

    report = classification_report(
        y_test, test_predictions, labels=LABELS, output_dict=True, zero_division=0
    )
    report_df = pd.DataFrame(report).transpose()
    report_df.to_csv(RESULTS_DIR / "test_classification_report.csv")

    cm = confusion_matrix(y_test, test_predictions, labels=LABELS)
    pd.DataFrame(
        cm,
        index=[f"actual_{label}" for label in LABELS],
        columns=[f"predicted_{label}" for label in LABELS],
    ).to_csv(RESULTS_DIR / "test_confusion_matrix.csv")

    # Store every mistake so at least five can be read and discussed.
    test_results = pd.DataFrame({
        "review": X_test.reset_index(drop=True),
        "actual": y_test.reset_index(drop=True),
        "predicted": pd.Series(test_predictions),
    })
    errors = test_results[test_results["actual"] != test_results["predicted"]].copy()
    errors.to_csv(RESULTS_DIR / "misclassified_reviews.csv", index=False)
    errors.head(20).to_csv(RESULTS_DIR / "first_20_mistakes_to_review.csv", index=False)

    # Save the selected fitted pipeline (vectorizer + classifier together).
    model_path = MODELS_DIR / "best_sentiment_pipeline.joblib"
    joblib.dump(best_pipeline, model_path)

    summary = {
        "selected_model": best_name,
        "selection_rule": "Highest validation macro F1",
        "test_metrics": {key: float(value) for key, value in test_metrics.items()
                         if key != "model"},
        "test_rows": int(len(X_test)),
        "misclassified_test_rows": int(len(errors)),
        "saved_model": str(model_path.relative_to(model_path.parents[1])),
    }
    with open(RESULTS_DIR / "final_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== FINAL TEST RESULTS ===")
    print(pd.Series(test_metrics).to_string())
    print("\nClassification report:\n", report_df.round(4))
    print("\nConfusion matrix (rows=actual, columns=predicted):\n", cm)
    print("\nMisclassified test reviews:", len(errors))
    print("Saved model:", model_path)
    print("Saved results in:", RESULTS_DIR)

    # Original sanity-check examples written for this project.
    sanity_reviews = [
        "I loved the characters, the performances were convincing, and the ending was beautiful.",
        "The plot was confusing, the acting felt lazy, and I regretted watching this film.",
        "The movie had a few good moments, but the slow story made it difficult to enjoy.",
    ]
    sanity_predictions = best_pipeline.predict(sanity_reviews)
    sanity_df = pd.DataFrame({
        "new_review": sanity_reviews,
        "predicted_sentiment": sanity_predictions,
    })
    sanity_df.to_csv(RESULTS_DIR / "sanity_check_predictions.csv", index=False)

    print("\n=== NEW ORIGINAL REVIEW PREDICTIONS ===")
    for review, prediction in zip(sanity_reviews, sanity_predictions):
        print(f"{prediction:8s} | {review}")


if __name__ == "__main__":
    main()
