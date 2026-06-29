# 📩 SMS Spam Detection using Machine Learning

An end-to-end Natural Language Processing (NLP) project that classifies SMS messages as **Spam** or **Ham (Not Spam)** using **Machine Learning** techniques.

The project uses **TF-IDF Vectorization** and the **Multinomial Naive Bayes** algorithm to build an efficient and accurate spam detection model.

---

## 🚀 Project Overview

Spam messages are a common problem in modern communication systems. This project aims to automatically detect whether an SMS message is **Spam** or **Ham** using Machine Learning and Natural Language Processing techniques.

The complete workflow includes:

- Data Loading and Exploration
- Data Cleaning
- Text Preprocessing
- Feature Extraction
- Model Training
- Model Evaluation
- Misclassification Analysis

---

## 📂 Dataset

This project uses the **SMS Spam Collection Dataset**.

- Total Messages: **5572**
- Classes:
  - **Ham (Legitimate Messages)**
  - **Spam (Unwanted Messages)**

Dataset Source:
https://archive.ics.uci.edu/ml/datasets/sms+spam+collection

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- NLTK
- Scikit-learn
- Matplotlib
- Seaborn
- Jupyter Notebook

---

## 📋 Project Workflow

### 1. Data Loading

The dataset is loaded using Pandas and the required columns are selected.

```python
df = pd.read_csv('spam.csv', encoding='latin-1')
```

---

### 2. Data Cleaning

- Removed unnecessary columns.
- Renamed columns for better readability.
- Checked missing values.
- Analyzed class distribution.

---

### 3. Text Preprocessing

Text preprocessing is one of the most important steps in NLP.

The following preprocessing techniques were applied:

✅ Lowercasing

✅ Removing punctuation and numbers

✅ Tokenization

✅ Stopword Removal

✅ Lemmatization

Example:

**Original Message:**

```text
WINNER!! You have won a FREE ticket. Call now!!!
```

**Processed Message:**

```text
winner free ticket call
```

---

## 🧹 Preprocessing Function

```python
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)

    tokens = nltk.word_tokenize(text)

    processed_tokens = []

    for word in tokens:
        if word not in stop_words and len(word) > 1:
            lemma = lemmatizer.lemmatize(word)
            processed_tokens.append(lemma)

    return ' '.join(processed_tokens)
```

---

## 🔢 Feature Extraction

Since Machine Learning models cannot understand raw text, text messages were converted into numerical representations.

Two vectorization techniques were explored:

### 1. Bag of Words (BoW)

Represents text by counting word occurrences.

### 2. TF-IDF (Term Frequency - Inverse Document Frequency)

Assigns importance scores to words based on their frequency across documents.

The final model uses:

```python
TfidfVectorizer(max_features=5000)
```

---

## 🤖 Machine Learning Model

The project uses:

# Multinomial Naive Bayes

Why Naive Bayes?

- Fast and efficient
- Performs exceptionally well on text classification tasks
- Handles high-dimensional sparse data effectively

Model Training:

```python
model = MultinomialNB()
model.fit(X_train, y_train)
```

---

## ✂️ Train-Test Split

The dataset was divided as follows:

- Training Data: **80%**
- Testing Data: **20%**

```python
train_test_split(
    X_tfidf,
    y,
    test_size=0.2,
    random_state=42
)
```

---

# 📊 Model Evaluation

The model was evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

---

## 📈 Performance Metrics

| Metric | Score |
|---------|-------|
| Accuracy | **97%** |
| Spam Precision | **99%** |
| Spam Recall | **79%** |
| Spam F1-Score | **88%** |

---

## 🔍 Classification Report

```text
              precision    recall  f1-score   support

Ham (0)          0.97       1.00      0.98       965
Spam (1)         0.99       0.79      0.88       150

accuracy                              0.97      1115
macro avg         0.98       0.89      0.93      1115
weighted avg      0.97       0.97      0.97      1115
```

---

# 📉 Confusion Matrix

The confusion matrix helps visualize model predictions.

## Model Performance Visualization

![Confusion Matrix](images/confusion_matrix.png)

---

## ⚠️ False Positives vs False Negatives

### False Positive (FP)

A legitimate message incorrectly classified as spam.

Example:

```text
Important email marked as Spam.
```

### False Negative (FN)

A spam message incorrectly classified as legitimate.

Example:

```text
Promotional message enters inbox.
```

For spam detection systems, minimizing False Positives is generally more important.

---

# 🔍 Misclassification Analysis

The project also identifies incorrectly classified messages for deeper analysis.

A CSV file containing misclassified messages is generated:

```text
misclassified_emails.csv
```

This helps understand:

- Why the model failed.
- Ambiguous messages.
- Possible areas of improvement.

---

# 📁 Project Structure

```text
SMS-Spam-Detection-ML/
│
├── images/
│   └── confusion_matrix.png
│
├── spam_detector.ipynb
├── spam.csv
├── misclassified_emails.csv
├── requirements.txt
├── README.md
├── .gitignore
│
└── .git/
```

---

# ▶️ How to Run the Project

## 1. Clone the Repository

```bash
git clone https://github.com/krishancodes/SMS-Spam-Detection-ML.git
```

## 2. Navigate to Project Directory

```bash
cd SMS-Spam-Detection-ML
```

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open:

```text
spam_detector.ipynb
```

and run all cells.

---

# 🔮 Future Improvements

- Build a Streamlit Web Application.
- Deploy the model online.
- Experiment with Logistic Regression and SVM.
- Use N-grams for better context understanding.
- Perform Hyperparameter Tuning.
- Explore Deep Learning models such as LSTM and BERT.

---

# 🌍 Real-World Applications

- Email Spam Filtering
- SMS Spam Detection
- Content Moderation
- Sentiment Analysis
- Fake News Detection
- Customer Support Automation

---

# 👨‍💻 Author

**Krishan Kumar**

GitHub: https://github.com/krishancodes

---

# ⭐ If you found this project useful, please consider giving it a star!
