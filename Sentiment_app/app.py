import streamlit as st
import joblib
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from csv_import import CsvReviewImportError, read_reviews_csv

# ------------------ PAGE CONFIG ------------------ #
st.set_page_config(
    page_title="Sentiment Analysis App",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ------------------ CUSTOM STYLING ------------------ #
st.markdown("""
    <style>
    .stApp {
        background-color: #f8f9fa;
        color: #212529;
        font-family: 'Segoe UI', sans-serif;
    }
    .stTextArea label {
        color: #212529 !important;
    }
    textarea {
        background-color: #ffffff !important;
        color: #212529 !important;
    }
    .custom-button {
        background-color: #007bff !important;
        color: white !important;
        font-weight: bold;
        border-radius: 8px;
        padding: 10px 20px;
    }
    .custom-box {
        font-weight: bold;
        border-radius: 10px;
        padding: 15px;
        margin-top: 15px;
        margin-bottom: 15px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
    }
    .positive-box {
        background-color: #d4edda;
        color: #155724;
        border: 1px solid #c3e6cb;
    }
    .negative-box {
        background-color: #f8d7da;
        color: #721c24;
        border: 1px solid #f5c6cb;
    }
    .neutral-box {
        background-color: #d1ecf1;
        color: #0c5460;
        border: 1px solid #bee5eb;
    }
    </style>
""", unsafe_allow_html=True)

# ------------------ LOAD MODELS ------------------ #
BASE_DIR = Path(__file__).resolve().parent
model = joblib.load(BASE_DIR / "voting_model.pkl")
vectorizer = joblib.load(BASE_DIR / "vectorizer.pkl")

# ------------------ TITLE ------------------ #
st.title("🧠 Sentiment Analysis App")
st.markdown("Analyze the sentiment of customer reviews using an ensemble ML model.")

# ------------------ INPUT ------------------ #
text_input = st.text_area("✍️ Enter a review below:", height=100)

def get_star_rating(confidence):
    stars = int(round(confidence / 20))  # 0–100 → 0–5 stars
    return "⭐" * stars + "☆" * (5 - stars)

def predict_reviews(reviews):
    vectorized_input = vectorizer.transform(reviews)
    predictions = model.predict(vectorized_input)
    probabilities = model.predict_proba(vectorized_input)
    confidences = np.max(probabilities, axis=1) * 100
    return predictions, probabilities, confidences

if st.button("🔍 Analyze", type="primary"):
    if text_input.strip():
        predictions, probabilities, confidences = predict_reviews([text_input])
        prediction = predictions[0]
        probability_row = probabilities[0]
        confidence = confidences[0]
        emoji_icon = {"positive": "😊", "negative": "😞", "neutral": "😐"}[prediction]

        # ---- Show Sentiment Result ---- #
        if prediction == "positive":
            st.markdown(f"<div class='custom-box positive-box'>✅ Positive Review {emoji_icon}</div>", unsafe_allow_html=True)
        elif prediction == "negative":
            st.markdown(f"<div class='custom-box negative-box'>❌ Negative Review {emoji_icon}</div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='custom-box neutral-box'>ℹ️ Neutral Review {emoji_icon}</div>", unsafe_allow_html=True)

        # ---- Show Confidence & Stars ---- #
        st.markdown(f"**Model Prediction:** `{prediction}`")
        st.markdown(f"**Confidence:** {confidence:.2f}%")
        st.markdown(f"**Star Rating:** {get_star_rating(confidence)}")
        st.progress(confidence / 100)

        # ---- Pie Chart for Sentiment Scores ---- #
        st.subheader("📈 Sentiment Distribution")
        labels = ["Positive", "Negative", "Neutral"]
        colors = ["#28a745", "#dc3545", "#6c757d"]
        fig, ax = plt.subplots()
        ax.pie(probability_row, labels=labels, autopct='%1.1f%%', colors=colors, startangle=140)
        ax.axis("equal")
        st.pyplot(fig)

st.markdown("---")
st.subheader("Batch Review CSV")
uploaded_csv = st.file_uploader(
    "Upload a CSV with a review, text, comment, feedback, or Xquik text column",
    type=["csv"],
)

if uploaded_csv is not None:
    try:
        batch_reviews, detected_column = read_reviews_csv(uploaded_csv)
    except CsvReviewImportError as exc:
        st.error(str(exc))
    else:
        st.caption(f"Detected `{detected_column}` with {len(batch_reviews)} usable reviews.")
        if st.button("Analyze CSV", type="primary"):
            review_texts = batch_reviews["review_text"].to_list()
            predictions, _, confidences = predict_reviews(review_texts)
            results = batch_reviews.copy()
            results["prediction"] = predictions
            results["confidence"] = np.round(confidences, 2)
            st.dataframe(results, use_container_width=True)
            st.download_button(
                "Download predictions",
                data=results.to_csv(index=False).encode("utf-8"),
                file_name="sentiment_predictions.csv",
                mime="text/csv",
            )
