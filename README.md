# IMDb Movie Review Sentiment Classification

A complete NLP classification project using the IMDb 50K movie-review dataset.

## Problem
Given a movie review, predict whether its sentiment is `positive` or `negative`.

- **Task:** Binary text classification
- **Input column:** `review`
- **Target column:** `sentiment`
- **Dataset:** [IMDb Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)
- **Dataset size:** 50,000 rows in the supplied CSV
- **Language:** English
- **License:** Check the license displayed on the Kaggle dataset page and record the exact license here before publishing.

## Project structure

```text
imdb-sentiment-project/
├── data/
│   ├── raw/                  # Put the original Kaggle CSV here
│   ├── processed/            # Cleaned CSV created by the script
│   └── README.md
├── docs/
│   └── project_paper.md      # 3–5 page paper template
├── models/                   # Best fitted pipeline saved here
├── results/                  # Metrics, reports and error analysis
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── explore.py
│   ├── data_processing.py
│   ├── train.py
│   └── predict.py
├── .gitignore
├── requirements.txt
└── README.md
```

## 1. Set up

Use Python 3.10 or newer.

```bash
python -m venv .venv
```

Activate it:

**Windows**
```bash
.venv\Scripts\activate
```

**macOS/Linux**
```bash
source .venv/bin/activate
```

Install packages:

```bash
pip install -r requirements.txt
```

## 2. Put the dataset in the correct location

Download the CSV from Kaggle and place it here:

```text
data/raw/IMDB Dataset.csv
```

Do not upload the raw dataset to GitHub unless its license permits redistribution. The `.gitignore` excludes raw and processed data by default.

## 3. Run the project in order

Run commands from the project root folder.

### Step A — Explore the raw data

```bash
python -m src.explore
```

This reports row and column counts, missing values, duplicate reviews, label counts, review lengths and HTML-tag frequency.

### Step B — Clean the dataset

```bash
python -m src.data_processing
```

This creates:

```text
data/processed/imdb_reviews_clean.csv
```

The script:
- checks the required columns;
- removes missing or empty reviews;
- normalizes sentiment labels;
- decodes HTML entities and removes HTML tags;
- normalizes whitespace;
- checks duplicate reviews for conflicting labels;
- removes duplicate review text;
- saves only `review` and `sentiment`.

### Step C — Train and compare models

```bash
python -m src.train
```

Three approaches are compared on identical train, validation and test partitions:

1. TF-IDF + Logistic Regression
2. TF-IDF + Multinomial Naive Bayes
3. TF-IDF + Linear Support Vector Machine

The training script:
- creates a stratified split;
- fits every vectorizer on training text only;
- selects the best model using validation macro F1;
- evaluates the selected model once on the held-out test set;
- compares unigram TF-IDF with unigram + bigram TF-IDF;
- saves metrics, a confusion matrix, classification report and misclassified examples;
- saves the selected fitted pipeline.

### Step D — Predict new reviews

```bash
python -m src.predict
```

The prediction script loads the saved pipeline and predicts three example reviews. Replace those examples with your own original sentences before submission.

## 4. Evaluation

The project reports:
- Accuracy
- Precision, recall and F1 for each class
- Macro F1
- Confusion matrix
- At least five misclassified test examples

Macro F1 gives equal importance to positive and negative classes. The dataset is balanced, but reporting per-class metrics is still useful.

## 5. Important methodology

- Duplicate reviews are removed before splitting.
- Train, validation and test sets are stratified.
- Vectorizers are fitted only on the training partition.
- Validation macro F1 selects the model.
- The test set is kept out of model selection.
- No English stopword list is used in the main models, so words such as `not` and `never` are retained.
- The unigram/bigram comparison uses the same data partitions.

## 6. Results

The scripts generate result files in `results/`. Do not write invented scores in this README. After running the project, copy the actual results into this section.

| Model | Validation macro F1 | Test accuracy | Test macro F1 |
|---|---:|---:|---:|
| TF-IDF + Logistic Regression | Run script | Run script | Run script |
| TF-IDF + Multinomial Naive Bayes | Run script | Run script | Run script |
| TF-IDF + Linear SVM | Run script | Run script | Run script |

**Selected model:** To be filled in after running `python -m src.train`.

## 7. Limitations

- The dataset contains English movie reviews, so results may not transfer to other languages or domains.
- Sarcasm, irony, mixed opinions and cultural context can be difficult to classify.
- Dataset labels may not capture every nuance of a review.
- The model learns statistical patterns rather than human-like understanding.

## 8. Reproducibility

The split uses a fixed random seed in `src/config.py`. Run the commands above from a fresh clone to recreate the cleaned data, comparison and saved model.
