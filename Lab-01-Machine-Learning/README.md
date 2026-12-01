# Lab 01: Sentiment Analysis Using Traditional Machine Learning

## 1. Laboratory Session
**Module:** PUSL3205 Large Language Models and Generative AI  
**Lab:** 01 - Sentiment Analysis Using Traditional Machine Learning

## 2. Objective
To practice basic NLP tasks including text preprocessing, feature extraction using Bag of Words (BOW) and training traditional machine learning models to classify text sentiment.

## 3. Tasks and Implementation
- **Dataset:** The UCI Sentiment Labelled Sentences dataset was loaded, combining Amazon, Yelp and IMDB reviews.
- **Preprocessing:** Text was lowercased, punctuation and numbers were removed, tokenized, stopwords were removed and words were lemmatized.
- **Feature Extraction:** Bag of Words (BOW) was applied using `CountVectorizer` (max_features=5000).
- **Model Training:** The dataset was split into 80% train and 20% test. Two models were trained: Logistic Regression and Linear SVM.

*(See the `notebook` folder for the full Jupyter Notebook implementation).*

## 4. Results and Evidence
Below is the evidence of the model's performance and frequent words:

**Top Frequent Words:**
![Word Frequency](screenshots/task3_word_frequency.png)

**Model Evaluation (Logistic Regression vs SVM):**
![Model Evaluation](screenshots/task7_evaluation_confusion_matrix.png) 
![Model Evaluation](screenshots/task7_evaluation_dataframe_table.png) 

**Preprocessing Comparison:**
![Preprocessing](screenshots/task2_preprocessing.png)

## 5. Observations and Reflection
- **Model Performance:** Both Logistic Regression and Linear SVM achieved similar accuracy (around 80%). Logistic Regression was slightly better in predicting positive/negative classes without bias.
- **Challenges:** The model struggled slightly with sarcasm and sentences with mixed sentiments (e.g., "The service was okay, nothing special" was classified as positive due to the word "okay"). 
- **Limitations of BOW:** Bag of Words ignores the context and grammar of the sentence. A next step would be to use TF-IDF or word embeddings (like Word2Vec) to capture semantic meaning.

## 6. Learning Outcomes
Through this lab, I learned how to apply core NLP preprocessing techniques, how to convert unstructured text into numerical features using BOW and how to evaluate classification models using Accuracy, Precision, Recall and F1-Score.
