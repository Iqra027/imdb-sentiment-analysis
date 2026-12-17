# IMDb Movie Review Sentiment Classification

**Author:** [Iqra Dahir Hassan]  
**Course:** NLP for Machine Learning Bootcamp  
**Task:** Binary sentiment classification  
**Dataset:** IMDb 50K Movie Reviews

> This is a paper template. Complete the bracketed sections only after running the scripts and reading the generated results. Do not invent metrics or claim experiments that were not performed.

## 1. Problem statement and motivation

This project investigates whether a machine learning model can classify the sentiment of an English-language movie review as positive or negative. Such a system can help summarize audience opinion across large collections of reviews. The task is binary text classification: the review is the input feature and the sentiment label is the target.

## 2. Dataset and preprocessing

The dataset is the IMDb Dataset of 50K Movie Reviews obtained from [Kaggle dataset URL]. The supplied CSV contains 50,000 rows and two columns: `review` and `sentiment`. In the uploaded copy, the labels are balanced: 25,000 positive and 25,000 negative reviews. There are no missing values in the original uploaded file. The initial exploration also identified repeated review texts and HTML-like markup.

The processing script removes missing and empty rows, normalizes labels, decodes HTML entities, removes HTML tags, normalizes whitespace, checks for conflicting labels among identical texts, and removes duplicate review text before splitting. The cleaned file contains [insert actual row count] rows.

The data is split into training, validation and test partitions using stratification and a fixed random seed. TF-IDF is fitted on training text only. The project retains negation words such as `not` and `never`.

## 3. Approaches

### 3.1 TF-IDF with Logistic Regression

TF-IDF represents each review as a sparse vector of word and phrase weights. Logistic Regression learns a linear decision boundary to distinguish positive from negative reviews.

### 3.2 TF-IDF with Multinomial Naive Bayes

Multinomial Naive Bayes estimates class probabilities from word-feature frequencies and applies Bayes' rule. It provides a probabilistic baseline that is commonly used for text classification.

### 3.3 TF-IDF with Linear Support Vector Machine

Linear SVM learns a separating hyperplane with a large margin between the two sentiment classes. It is a strong linear text-classification approach.

All three models use the same train, validation and test partitions. The selected model is the one with the highest validation macro F1.

## 4. Results and discussion

Insert the actual comparison table from `results/validation_model_comparison.csv` and the test classification report from `results/test_classification_report.csv`.

The selected model was [insert model]. Its test accuracy was [value] and its test macro F1 was [value]. The model was selected using validation macro F1 so that the test partition remained reserved for final evaluation.

The preprocessing experiment compared unigram-only TF-IDF with unigram-and-bigram TF-IDF. The validation results were [insert actual results]. Discuss whether two-word phrases helped.

## 5. Error analysis and examples

Read at least five rows from `results/first_20_mistakes_to_review.csv`. Discuss the actual review text and the predicted/true labels. Look for patterns such as sarcasm, mixed sentiment, negation, unusual vocabulary, plot summaries, or reviews whose sentiment is ambiguous.

Include the three original sanity-check predictions from `results/sanity_check_predictions.csv`. Explain whether each prediction seems reasonable and why.

## 6. Limitations and lessons learned

The dataset contains English movie reviews and may not represent other domains, languages or user groups. Sentiment can be nuanced: sarcasm, irony, mixed opinions and context may confuse a bag-of-words model. The labels simplify a complex human opinion into two classes. Future work could explore word embeddings, contextual transformer models, calibration, cross-domain evaluation and more detailed sentiment labels.

## References

- IMDb 50K Movie Reviews dataset: https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews
- Course repository: https://github.com/somastllc/nov-nlp-for-machine-learning-bootcamp
