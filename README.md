# 🧠 Sentiment Analysis for Product Reviews

A machine learning project that classifies Amazon product reviews as **Positive**, **Negative**, or **Neutral**. Four ML models were trained, compared, and combined into a Voting Ensemble — deployed as an interactive Streamlit web application.

> **NED University of Engineering & Technology** — Department of Computer Science & IT  
> Course: Machine Learning (CT-378)

---

## 👥 Team

| Name | Roll No |
|------|---------|
| Iqra Nawaz | DT-22005 |
| Sameen Fatima | DT-22027 |
| Laiba Nadeem | DT-22028 |

---

## ✨ Features

- Classifies review text into **Positive 😊**, **Negative 😞**, or **Neutral 😐**
- Displays **confidence score** and **star rating** (0–5 ⭐) based on model probability
- Shows **sentiment distribution pie chart** for each prediction
- Built with a **Voting Ensemble** of 4 ML models for robust classification
- Clean, color-coded Streamlit UI with custom CSS styling

---

## 🤖 Models Trained & Compared

| Model | Description |
|-------|-------------|
| Logistic Regression | Linear classifier with TF-IDF features |
| Random Forest | Ensemble of decision trees |
| Support Vector Machine (SVM) | Hyperplane-based classifier, strong on high-dimensional text |
| Naive Bayes | Probabilistic classifier, fast and effective on text |
| **Voting Ensemble** (deployed) | Combines all 4 models via soft voting |

**Best performers after hyperparameter tuning:** SVM and Random Forest

All models were evaluated on: Accuracy · Precision · Recall · F1-Score

---

## 🔄 Pipeline

```
Raw Text Reviews
      │
      ▼
Text Cleaning (lowercase, remove punctuation, stopwords)
      │
      ▼
Tokenization
      │
      ▼
TF-IDF Vectorization
      │
      ▼
Model Training (LR / RF / SVM / Naive Bayes)
      │
      ▼
Hyperparameter Tuning
      │
      ▼
Voting Ensemble → Streamlit App
```

---

## 📁 Repository Structure

```
project/
│
├── Sentiment_app/
│   ├── app.py                  # Streamlit web application
│   ├── voting_model.pkl        # Trained Voting Ensemble model
│   ├── vectorizer.pkl          # Fitted TF-IDF vectorizer
│   └── results.pkl             # Saved model evaluation results
│
├── ML_Project.ipynb            # Full training notebook (all 4 models + tuning)
├── ML_PROJECT_REPORT.pdf       # Complete project report
└── README.md
```

> **Note:** Dataset files (`Amazon_Food_Reviews.xlsx`, `Datafiniti_Amazon_Consumer_Reviews.xlsx`) are not included due to file size (~550 MB total). Download them from [Kaggle — Amazon Fine Food Reviews](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews).

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| ML Models | scikit-learn (LR, RF, SVM, Naive Bayes, VotingClassifier) |
| Feature Extraction | TF-IDF Vectorization |
| Web App | Streamlit |
| Visualization | Matplotlib |
| Model Persistence | joblib |

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/laibanadeem03-stack/sentiment-analysis-product-reviews.git
cd sentiment-analysis-product-reviews/Sentiment_app
```

### 2. Install dependencies
```bash
pip install streamlit scikit-learn joblib numpy matplotlib
```

### 3. Fix model paths in app.py
Open `app.py` and update these two lines to use relative paths:
```python
# Replace this:
model = joblib.load(r"C:\Users\User\Documents\...\voting_model.pkl")
vectorizer = joblib.load(r"C:\Users\User\Documents\...\vectorizer.pkl")

# With this:
model = joblib.load("voting_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")
```

### 4. Run the app
```bash
streamlit run app.py
```

---

## 📄 License

This project is licensed under the MIT License.
