# IMDb Movie Review Sentiment Classification Using Machine Learning

**Author:** Iqra Dahir Hassan  
**Course:** NLP for Machine Learning Bootcamp  
**Project type:** Supervised binary text classification  
**Dataset:** IMDb 50K Movie Reviews

## Abstract

This project investigates the use of traditional machine-learning algorithms for sentiment classification of movie reviews. The objective is to predict whether an English-language IMDb review expresses positive or negative sentiment. The project uses the IMDb 50K Movie Reviews dataset and compares three approaches: TF-IDF with Logistic Regression, TF-IDF with Multinomial Naive Bayes, and TF-IDF with Linear Support Vector Machine (SVM). The text is cleaned and converted into numerical features using TF-IDF. The models are compared using validation macro F1, accuracy, precision, recall and F1-score. Linear SVM achieves the strongest performance, with 91.69% test accuracy and 91.69% test macro F1. The findings demonstrate that traditional machine-learning methods can perform effectively on binary sentiment classification, although they still face challenges with complex language and mixed opinions.

## 1. Problem Statement and Motivation

Online movie reviews contain valuable information about audience opinions and experiences. However, reading and categorizing thousands of reviews manually can be time-consuming.

Natural Language Processing (NLP) provides techniques for processing text and identifying patterns that can support automated sentiment classification.

The purpose of this project is to develop a machine-learning system that classifies movie reviews into two sentiment categories:

- Positive: the review expresses a favorable opinion.
- Negative: the review expresses an unfavorable opinion.

This is a supervised binary classification problem. The review text is the input feature, while the sentiment label is the target.

The project also aims to compare different machine-learning algorithms and investigate whether including bigrams improves text classification performance.

## 2. Dataset and Preprocessing

### 2.1 Dataset description

The dataset used in this project is the IMDb Dataset of 50K Movie Reviews, obtained from Kaggle:

https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews

The original dataset contains 50,000 movie reviews and two columns:

- `review`: the written movie review.
- `sentiment`: the corresponding positive or negative label.

The original dataset contains 25,000 positive reviews and 25,000 negative reviews. Initial exploration found no missing values in the supplied CSV. It also identified repeated review texts and HTML-like markup.

After cleaning and removing duplicate review text, the processed dataset contained 49,578 reviews.

### 2.2 Text preprocessing

The preprocessing stage was implemented in Python using pandas, regular expressions and HTML utilities.

The following operations were performed:

1. Missing review text and labels were removed.
2. Sentiment labels were normalized to lowercase.
3. HTML entities were decoded.
4. HTML tags were removed.
5. Extra whitespace was normalized.
6. Empty reviews were removed.
7. Duplicate review texts were checked for conflicting labels and then removed.

Removing duplicate reviews before splitting helps prevent identical text from appearing in both training and evaluation partitions.

The project deliberately did not remove English stopwords in its main models. This decision preserves important negation words such as "not" and "never", which can change the meaning of a review.

### 2.3 Dataset splitting

The cleaned dataset was divided into three stratified partitions:

- Approximately 65% training data.
- Approximately 15% validation data.
- Approximately 20% test data.

A fixed random seed was used to support reproducibility.

The TF-IDF vectorizers were fitted using training data only. The validation set was used for model selection, while the test set was kept separate for final evaluation.

## 3. Machine-Learning Approaches

Three classification approaches were implemented using Scikit-learn pipelines.

### 3.1 TF-IDF with Logistic Regression

Term Frequency–Inverse Document Frequency (TF-IDF) represents documents numerically by assigning weights to words and phrases.

Logistic Regression learns a decision boundary that separates positive and negative reviews using these numerical features.

This approach provides a strong and interpretable baseline for text classification.

### 3.2 TF-IDF with Multinomial Naive Bayes

Multinomial Naive Bayes is a probabilistic classification algorithm based on Bayes' theorem.

It estimates the relationship between text features and sentiment classes. It is commonly used for text classification because it is computationally efficient and provides a useful comparison with linear classifiers.

### 3.3 TF-IDF with Linear Support Vector Machine

Linear SVM learns a separating boundary between positive and negative review representations.

It aims to maximize the margin between the classes. Linear SVM is often effective for high-dimensional, sparse text features such as TF-IDF.

### 3.4 Model selection

All three approaches used the same training, validation and test partitions.

The model with the highest validation macro F1 was selected. After selection, each approach was refitted using the combined training and validation data and evaluated on the same held-out test set.

## 4. Results and Discussion

### 4.1 Model comparison

The following table presents the actual results produced by the project.

| Model | Validation macro F1 | Test accuracy | Test macro F1 |
|---|---:|---:|---:|
| Logistic Regression | 89.87% | 90.28% | 90.28% |
| Multinomial Naive Bayes | 88.41% | 89.22% | 89.22% |
| Linear SVM | **91.34%** | **91.69%** | **91.69%** |

Linear SVM achieved the highest validation macro F1 at 91.34%, so it was selected as the best model.

On the held-out test set, Linear SVM achieved 91.69% accuracy and 91.69% macro F1. Logistic Regression achieved 90.28% for both measures, while Multinomial Naive Bayes achieved 89.22%.

These results indicate that Linear SVM performed best among the three approaches in this experiment.

### 4.2 Classification report

The selected Linear SVM model produced the following class-level results:

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Negative | 92.68% | 90.46% | 91.56% |
| Positive | 90.76% | 92.91% | 91.82% |

The negative class achieved higher precision, while the positive class achieved higher recall.

This means that the model was more precise when predicting negative reviews, while it identified a larger proportion of the actual positive reviews.

### 4.3 Confusion matrix

The test confusion matrix was:

| Actual / Predicted | Negative | Positive |
|---|---:|---:|
| Negative | 4,468 | 471 |
| Positive | 353 | 4,624 |

Out of 9,916 test reviews, the model correctly classified 9,092 and incorrectly classified 824.

The results demonstrate that the model can distinguish between the two sentiment classes with strong overall performance, although some reviews remain difficult to classify.

### 4.4 Preprocessing experiment

An additional experiment compared unigram-only TF-IDF with unigram-and-bigram TF-IDF using Logistic Regression.

| Representation | Validation accuracy | Validation macro F1 |
|---|---:|---:|
| Unigrams only | 89.31% | 89.31% |
| Unigrams + bigrams | 89.87% | 89.87% |

The unigram-and-bigram representation improved validation accuracy and macro F1 by approximately 0.56 percentage points.

This suggests that considering pairs of neighboring words can provide useful information for sentiment classification. Phrases such as "not good" may communicate a different sentiment from the individual word "good".

## 5. Error Analysis and Sanity Checks

The selected model incorrectly classified 824 test reviews. Reviewing examples from the generated error-analysis file helped identify some limitations.

Five observed error patterns included:

1. **Context-dependent language:** One negative review contained a discussion of how people work in film studios. Its meaning was difficult to determine from individual word associations alone.
2. **Detailed positive opinions:** A positive review discussing the film *Armored* and comparing its directors with other filmmakers was predicted as negative. Its detailed language may have made the overall sentiment less obvious.
3. **Mixed evaluations:** A positive review of a low-budget space movie contained nuanced opinions about its quality and originality.
4. **Contrasting opinions:** A negative review praised some previous films by a director but expressed disappointment with another film. Positive expressions in the review may have influenced the prediction.
5. **Qualified praise:** A positive review of a Christian film included both criticism and praise, making its overall sentiment more difficult to identify.

These examples show that sentiment is not always expressed through consistently positive or negative words. Traditional TF-IDF models may struggle when a review contains contrasting opinions, context-dependent expressions or detailed discussion.

### 5.1 New-review sanity checks

The trained model was also tested using three original review examples that were not copied from the dataset.

| Example review | Prediction |
|---|---|
| A review praising the characters, performances and ending | Positive |
| A review criticizing the plot and acting | Negative |
| A review mentioning good moments but criticizing the slow story | Negative |

The predictions appeared reasonable based on the wording of the examples. However, these checks are illustrative and do not replace evaluation on the labelled test set.

## 6. Limitations and Lessons Learned

Although the selected model achieved 91.69% test accuracy, several limitations remain.

First, the dataset focuses on English-language movie reviews. Therefore, the model may not perform equally well on reviews from other domains or languages.

Second, TF-IDF represents text through word and phrase statistics. It does not fully understand context, sarcasm, irony or the relationships between ideas across a long review.

Third, binary sentiment labels simplify opinions that may contain both positive and negative elements.

This project provided practical experience in text preprocessing, feature extraction, supervised classification, model comparison, evaluation metrics, error analysis and model persistence.

Future work could investigate Word2Vec embeddings, contextual language representations and transformer-based models. Further experiments could also explore different preprocessing techniques and test the model on reviews from other domains.

## References

Kaggle. IMDb Dataset of 50K Movie Reviews. https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews
NLP for Machine Learning Bootcamp repository. https://github.com/somastllc/nov-nlp-for-machine-learning-bootcamp

