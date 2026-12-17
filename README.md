# IMDb Movie Review Sentiment Classification

An NLP project that uses machine learning to classify IMDb movie reviews as positive or negative.

## 1. Project overview

- **Task:** Binary sentiment classification
- **Dataset:** IMDb 50K Movie Reviews
- **Input:** Movie review text (`review`)
- **Target:** Sentiment (`sentiment`)
- **Language:** English
- **Models:** Logistic Regression, Multinomial Naive Bayes, Linear SVM
- **Best model:** TF-IDF + Linear SVM

The objective is to investigate how different traditional machine-learning algorithms perform when classifying movie-review sentiment.

## 2. Dataset

The dataset was obtained from Kaggle:

[IMDb Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)

The original CSV contains 50,000 reviews, with 25,000 positive and 25,000 negative labels. After cleaning and removing duplicate review text, the processed dataset contains 49,578 reviews.

**Dataset license:** Check the license shown on the Kaggle dataset page and record its exact name before redistributing the dataset. The dataset itself is not included in this repository.

## 3. Project structure

```text
imdb-sentiment-analysis/
├── data/
│   └── README.md
├── docs/
│   └── project_paper.md
├── models/
├── results/
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── explore.py
│   ├── data_processing.py
│   ├── train.py
│   └── predict.py
├── .gitignore
├── README.md
└── requirements.txt
```

Generated datasets and model files are excluded from version control by `.gitignore`. The scripts recreate them locally.

## 4. Installation

Python 3.10 or newer is recommended.

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Download the dataset from Kaggle and place `IMDB Dataset.csv` in:

```text
data/raw/IMDB Dataset.csv
```

## 5. Run the project

Run the following commands from the project root.

**Step 1 — Explore the dataset**

```bash
python -m src.explore
```

**Step 2 — Clean the data**

```bash
python -m src.data_processing
```

**Step 3 — Train and evaluate the models**

```bash
python -m src.train
```

**Step 4 — Predict new reviews**

```bash
python -m src.predict
```

## 6. Methodology

The project follows a supervised text-classification workflow:

1. Explore the raw dataset.
2. Clean HTML markup, whitespace and sentiment labels.
3. Remove missing, empty and duplicate reviews.
4. Split the data into stratified training, validation and test sets.
5. Convert review text into numerical features using TF-IDF.
6. Train and compare three machine-learning classifiers.
7. Select the best model using validation macro F1.
8. Evaluate all three approaches on the same held-out test set.
9. Analyze misclassified reviews.
10. Save the selected fitted pipeline.

The split uses a fixed random seed. The approximate proportions are 65% training, 15% validation and 20% testing.

TF-IDF uses unigrams and bigrams in the main model comparison. English stopword removal is not applied, preserving negation words such as `not` and `never`.

## 7. Model comparison

The following results were obtained from the project execution.

| Model | Validation macro F1 | Test accuracy | Test macro F1 |
|---|---:|---:|---:|
| TF-IDF + Logistic Regression | 89.87% | 90.28% | 90.28% |
| TF-IDF + Multinomial Naive Bayes | 88.41% | 89.22% | 89.22% |
| TF-IDF + Linear SVM | **91.34%** | **91.69%** | **91.69%** |

Linear SVM was selected because it achieved the highest validation macro F1. It also achieved the highest test accuracy and macro F1.

### Best model test results

- Test reviews: 9,916
- Correct predictions: 9,092
- Incorrect predictions: 824
- Accuracy: 91.69%
- Macro precision: 91.72%
- Macro recall: 91.69%
- Macro F1: 91.69%

### Confusion matrix

| Actual / Predicted | Negative | Positive |
|---|---:|---:|
| Negative | 4,468 | 471 |
| Positive | 353 | 4,624 |

## 8. Preprocessing experiment

A validation experiment compared Logistic Regression using unigram-only TF-IDF with unigram-and-bigram TF-IDF.

| Representation | Validation accuracy | Validation macro F1 |
|---|---:|---:|
| Unigrams only | 89.31% | 89.31% |
| Unigrams + bigrams | 89.87% | 89.87% |

Adding bigrams improved validation accuracy and macro F1 by approximately 0.56 percentage points. This suggests that two-word phrases provided useful information for sentiment classification in this experiment.

## 9. Error analysis

The selected model made 824 incorrect predictions on the held-out test set.

Reviewing misclassified examples showed challenges involving:

- Mixed positive and negative opinions in the same review.
- Reviews that praise some aspects but criticize others.
- Context-dependent expressions and nuanced language.
- Long reviews containing words associated with both sentiment classes.

These examples demonstrate that traditional TF-IDF models can identify useful word patterns but may struggle with context, irony and complex opinions.

## 10. Limitations and future work

The project focuses on English-language movie reviews and binary sentiment labels. Its performance may not transfer to other languages or domains.

TF-IDF represents text through word and phrase statistics rather than deep contextual meaning. Future improvements could include Word2Vec, contextual embeddings, transformer-based models, and evaluation on reviews from other domains.

## 11. Reproducibility

The source code, configuration, requirements and result-generation scripts are included in this repository. The fixed random seed supports reproducibility when the same dataset and software environment are used.

## References

- IMDb 50K Movie Reviews dataset: https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews
- NLP for Machine Learning Bootcamp: https://github.com/somastllc/nov-nlp-for-machine-learning-bootcamp
