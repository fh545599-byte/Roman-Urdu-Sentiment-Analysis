
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import tokenizer_from_json
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Embedding, SimpleRNN, LSTM
from tensorflow.keras.layers import Dropout, Dense


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="RU Sentiment AI",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #0B1120;
    color: #F8FAFC;
}

[data-testid="stSidebar"] {
    background: #111B2E;
    border-right: 1px solid #26364D;
}

[data-testid="stHeader"] {
    background: rgba(11,17,32,0.95);
}

.hero {
    background: linear-gradient(120deg, #172C4B, #123C52);
    padding: 35px;
    border-radius: 20px;
    border: 1px solid #294968;
    margin-bottom: 25px;
}

.hero h1 {
    color: #FFFFFF;
    font-size: 38px;
    font-weight: 800;
    margin-bottom: 8px;
}

.hero p {
    color: #C5D5E8;
    font-size: 15px;
}

.metric-card {
    background: #152238;
    border: 1px solid #293B55;
    padding: 22px;
    border-radius: 16px;
    min-height: 115px;
}

.metric-label {
    color: #9BAFC9;
    font-size: 13px;
}

.metric-value {
    color: #FFFFFF;
    font-size: 27px;
    font-weight: 800;
    margin-top: 8px;
}

.result-card {
    padding: 28px;
    border-radius: 18px;
    text-align: center;
    margin-top: 15px;
    border: 1px solid #334155;
}

.result-card h2 {
    font-size: 30px;
    margin: 8px 0;
}

.result-card p {
    color: #CBD5E1;
}

.positive {
    background: linear-gradient(135deg, #103D35, #14532D);
}

.negative {
    background: linear-gradient(135deg, #4A202A, #7F1D1D);
}

.neutral {
    background: linear-gradient(135deg, #26364D, #334155);
}

.section-heading {
    color: #FFFFFF;
    font-size: 23px;
    font-weight: 750;
    margin-top: 20px;
    margin-bottom: 12px;
}

.info-box {
    background: #152238;
    border: 1px solid #293B55;
    padding: 18px;
    border-radius: 14px;
    color: #C5D5E8;
}

.stButton > button {
    background: linear-gradient(90deg, #2563EB, #0891B2);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 25px;
    font-weight: 700;
    min-height: 45px;
    width: 100%;
}

.stButton > button:hover {
    border: 1px solid #67E8F9;
    color: white;
}

textarea {
    background: #152238 !important;
    color: white !important;
    border-radius: 12px !important;
}

div[data-testid="stMetric"] {
    background: #152238;
    border: 1px solid #293B55;
    padding: 15px;
    border-radius: 12px;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# ---------------- TEXT PREPROCESSING ----------------

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# ---------------- MODEL LOADING ----------------

@st.cache_resource
def load_project():

    with open(BASE_DIR / "tokenizer.json", "r", encoding="utf-8") as f:
        tokenizer_json = f.read()

    tokenizer = tokenizer_from_json(tokenizer_json)

    with open(BASE_DIR / "label_mapping.json", "r", encoding="utf-8") as f:
        label_mapping = json.load(f)

    with open(BASE_DIR / "max_length.txt", "r") as f:
        max_length = int(f.read().strip())

    def build_model(model_type):

        if model_type == "RNN":
            recurrent_layer = SimpleRNN(64)
        else:
            recurrent_layer = LSTM(64)

        model = Sequential([
            Input(shape=(max_length,)),
            Embedding(input_dim=10000, output_dim=64),
            recurrent_layer,
            Dropout(0.3),
            Dense(32, activation="relu"),
            Dense(3, activation="softmax")
        ])

        model(np_dummy(max_length), training=False)

        return model

    rnn_model = build_model("RNN")
    lstm_model = build_model("LSTM")

    rnn_model.load_weights(BASE_DIR / "rnn_model.weights.h5")
    lstm_model.load_weights(BASE_DIR / "lstm_model.weights.h5")

    return tokenizer, label_mapping, max_length, rnn_model, lstm_model


def np_dummy(max_length):
    return np.zeros((1, max_length), dtype=np.int32)


# ---------------- PREDICTION ----------------

def predict_sentiment(text, tokenizer, max_length, model):

    cleaned = clean_text(text)

    sequence = tokenizer.texts_to_sequences([cleaned])

    padded = pad_sequences(
        sequence,
        maxlen=max_length,
        padding="post",
        truncating="post"
    )

    probabilities = model.predict(padded, verbose=0)[0]

    predicted_index = int(np.argmax(probabilities))
    return predicted_index, probabilities


# ---------------- LOAD PROJECT ----------------

try:
    tokenizer, label_mapping, max_length, rnn_model, lstm_model = load_project()

except Exception as e:
    st.error("Model loading failed. Please check your project files.")
    st.exception(e)
    st.stop()


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.markdown("## 💬 RU Sentiment AI")
    st.caption("DEEP LEARNING PROJECT")
    st.divider()

    page = st.radio(
        "NAVIGATION",
        ["🏠 Dashboard", "🔍 Sentiment Analyzer", "📊 Model Comparison", "ℹ️ About Project"]
    )

    st.divider()

    st.markdown("### 🧠 AI MODELS")
    st.markdown("🟦 SimpleRNN")
    st.markdown("🟪 LSTM")

    st.divider()

    st.caption("Roman Urdu Sentiment Analysis")
    st.caption("Built with TensorFlow & Streamlit")


# ---------------- DASHBOARD ----------------

if page == "🏠 Dashboard":

    st.markdown("""
    <div class="hero">
        <h1>Understand Every Review.</h1>
        <p>
        An intelligent Roman Urdu sentiment analysis system
        powered by SimpleRNN and LSTM deep learning models.
        </p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">DEEP LEARNING MODELS</div>
            <div class="metric-value">02</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">SENTIMENT CLASSES</div>
            <div class="metric-value">03</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">MAX SEQUENCE LENGTH</div>
            <div class="metric-value">38</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-heading">What can this AI do?</div>',
                unsafe_allow_html=True)

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("""
        <div class="info-box">
        <h3>🔍 Sentiment Detection</h3>
        Analyze Roman Urdu text and identify whether
        the sentiment is Positive, Negative or Neutral.
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="info-box">
        <h3>⚖️ Model Comparison</h3>
        Compare SimpleRNN and LSTM predictions
        using the same input text.
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-heading">Try a sample review</div>',
                unsafe_allow_html=True)

    if st.button("Analyze a sample review"):
        st.session_state["selected_page"] = "🔍 Sentiment Analyzer"
        st.session_state["sample_text"] = "Bohat achi product hai mujhe pasand ayi"
        st.rerun()


# ---------------- SENTIMENT ANALYZER ----------------

elif page == "🔍 Sentiment Analyzer":

    st.markdown('<div class="section-heading">🔍 Sentiment Analyzer</div>',
                unsafe_allow_html=True)

    st.write("Enter any Roman Urdu sentence to analyze its sentiment.")

    sample_reviews = [
        "Bohat achi product hai mujhe pasand ayi",
        "Ye product bilkul fazool hai",
        "Product theek hai lekin quality average hai"
    ]

    selected_sample = st.selectbox(
        "Or choose a sample review",
        ["Write your own review"] + sample_reviews
    )

    default_text = st.session_state.pop("sample_text", "")

    if selected_sample != "Write your own review":
        default_text = selected_sample

    review = st.text_area(
        "Your Roman Urdu Review",
        value=default_text,
        height=130,
        placeholder="Example: Ye product bohat achi hai aur quality bhi zabardast hai..."
    )

    model_choice = st.radio(
        "Select prediction model",
        ["Both Models", "SimpleRNN", "LSTM"],
        horizontal=True
    )

    if st.button("✨ Analyze Sentiment"):

        if not review.strip():
            st.warning("Please enter a review first.")

        else:

            results = {}

            with st.spinner("AI is analyzing your review..."):

                if model_choice in ["Both Models", "SimpleRNN"]:
                    results["SimpleRNN"] = predict_sentiment(
                        review, tokenizer, max_length, rnn_model
                    )

                if model_choice in ["Both Models", "LSTM"]:
                    results["LSTM"] = predict_sentiment(
                        review, tokenizer, max_length, lstm_model
                    )

            st.session_state["results"] = results
            st.session_state["last_review"] = review

    if "results" in st.session_state:

        st.markdown("---")
        st.markdown('<div class="section-heading">Prediction Results</div>',
                    unsafe_allow_html=True)

        results = st.session_state["results"]

        sentiment_colors = {
            "Positive": ("positive", "😊"),
            "Negative": ("negative", "😞"),
            "Neutral": ("neutral", "😐")
        }

        cols = st.columns(len(results))

        for col, (model_name, result) in zip(cols, results.items()):

            predicted_index, probabilities = result

            sentiment = label_mapping[str(predicted_index)]
            css_class, emoji = sentiment_colors[sentiment]

            with col:

                st.markdown(f"""
                <div class="result-card {css_class}">
                    <p>{model_name}</p>
                    <h2>{emoji} {sentiment}</h2>
                    <p>Confidence Score</p>
                    <h2>{probabilities[predicted_index]*100:.2f}%</h2>
                </div>
                """, unsafe_allow_html=True)

                chart_data = pd.DataFrame({
                    "Sentiment": [
                        label_mapping[str(i)] for i in range(3)
                    ],
                    "Confidence (%)": probabilities * 100
                }).set_index("Sentiment")

                st.markdown("#### Confidence Breakdown")
                st.bar_chart(chart_data)

        st.caption(
            "Confidence scores represent model output probabilities, "
            "not guaranteed correctness."
        )


# ---------------- MODEL COMPARISON ----------------

elif page == "📊 Model Comparison":

    st.markdown('<div class="section-heading">📊 Model Performance</div>',
                unsafe_allow_html=True)

    st.write("Test-set results from the same dataset and test split.")

    comparison = pd.DataFrame({
        "Model": ["SimpleRNN", "LSTM"],
        "Test Accuracy": [48.62, 60.99]
    })

    c1, c2 = st.columns(2)

    with c1:
        st.metric("SimpleRNN Accuracy", "48.62%")

    with c2:
        st.metric("LSTM Accuracy", "60.99%", delta="+12.37 percentage points")

    st.markdown("#### Accuracy Comparison")

    chart_df = comparison.set_index("Model")
    st.bar_chart(chart_df)

    st.markdown("#### Classification Report")

    report = pd.DataFrame({
        "Class": ["Negative", "Neutral", "Positive"],
        "RNN F1-score": [0.14, 0.63, 0.38],
        "LSTM F1-score": [0.52, 0.68, 0.59]
    })

    st.dataframe(report, use_container_width=True, hide_index=True)

    st.info(
        "On this test split, LSTM achieved higher accuracy than SimpleRNN. "
        "Both models still have room for improvement."
    )


# ---------------- ABOUT PROJECT ----------------

elif page == "ℹ️ About Project":

    st.markdown('<div class="section-heading">ℹ️ About This Project</div>',
                unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box">
        <h3>Roman Urdu Sentiment Analysis</h3>
        This project uses deep learning to classify Roman Urdu
        text into three sentiment categories:
        <b>Positive, Negative and Neutral.</b>
        <br><br>
        Two recurrent neural network architectures are implemented:
        SimpleRNN and LSTM.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("#### Technology Stack")

    st.write("""
    - Python
    - TensorFlow / Keras
    - Streamlit
    - NumPy and Pandas
    - Scikit-learn
    """)

    st.markdown("#### Dataset & Training")

    st.write("""
    - Cleaned dataset: 19,563 records
    - Training samples: 13,694
    - Validation samples: 2,934
    - Test samples: 2,935
    - Vocabulary limit: 10,000
    - Maximum sequence length: 38
    - Sentiment classes: Negative, Neutral, Positive
    """)

    st.markdown("#### Project Objective")

    st.write(
        "The main objective is to implement and compare SimpleRNN "
        "and LSTM models for Roman Urdu sentiment classification."
    )

    st.caption("Academic project | Deep Learning")
