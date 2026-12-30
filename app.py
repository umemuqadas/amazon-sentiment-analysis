import html
import os
import sys
from datetime import datetime

import joblib
import streamlit as st

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from preprocessing import clean_text

MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "sentiment_model.joblib")
VECTORIZER_PATH = os.path.join(PROJECT_ROOT, "models", "tfidf_vectorizer.joblib")


@st.cache_resource
def load_model_and_vectorizer():
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer


# ---------- Styling ----------
st.set_page_config(page_title="Amazon Sentiment Analysis", page_icon="✨", layout="centered")

st.markdown(
    """
    <style>
    /* ---------- Page background: purple gradient ---------- */
    .stApp, html, body, [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #6466e8 0%, #7b5ce8 55%, #8b5cf6 100%) !important;
    }
    header[data-testid="stHeader"] {
        background: transparent;
    }
    [data-testid="stToolbar"] {
        display: none;
    }
    #MainMenu, footer {
        visibility: hidden;
    }

    /* ---------- White card ---------- */
    .block-container, [data-testid="stMainBlockContainer"] {
        max-width: 600px;
        margin-top: 30px;
        margin-bottom: 30px;
        padding: 38px 34px 30px 34px;
        background: #ffffff;
        border-radius: 24px;
        box-shadow: 0 14px 44px rgba(24, 12, 64, 0.28);
    }

    /* ---------- Header ---------- */
    .header-title {
        text-align: center;
        font-size: 2.1rem;
        font-weight: 800;
        letter-spacing: -0.5px;
        margin: 6px 0 4px 0;
        color: #2b2b2b;
    }
    .header-subtitle {
        text-align: center;
        font-size: 1.02rem;
        color: #6b7280;
        margin-bottom: 26px;
    }

    /* ---------- Text area ---------- */
    [data-testid="stTextArea"] textarea {
        border-radius: 12px !important;
        border: 1.5px solid #d1d5db !important;
        padding: 12px 14px !important;
        font-family: "Courier New", ui-monospace, monospace !important;
        font-size: 0.98rem !important;
        line-height: 1.5 !important;
        min-height: 118px !important;
        height: 118px !important;
        color: #1f2937 !important;
        background: #ffffff !important;
    }
    [data-testid="stTextArea"] textarea:focus {
        border-color: #7c5ce8 !important;
        box-shadow: 0 0 0 2px rgba(124, 92, 232, 0.18) !important;
    }

    /* ---------- Buttons ---------- */
    div[data-testid="stHorizontalBlock"] {
        justify-content: center !important;
        align-items: center !important;
        gap: 14px !important;
        margin-top: 18px !important;
    }
    div[data-testid="stColumn"] {
        flex: 0 0 auto !important;
        width: auto !important;
        max-width: none !important;
    }
    div[data-testid="stButton"] > button {
        border: none !important;
        border-radius: 999px !important;
        height: auto !important;
        min-height: 44px !important;
        padding: 0.6rem 1.6rem !important;
        font-weight: 700 !important;
        font-size: 0.98rem !important;
        transition: transform 0.06s ease, filter 0.15s ease !important;
        box-shadow: none !important;
    }
    div[data-testid="stButton"] > button:active {
        transform: scale(0.98) !important;
    }
    /* Analyze button: purple gradient */
    div[data-testid="stButton"] > button[kind="primary"],
    div[data-testid="stButton"] > button[data-testid="baseButton-primary"],
    div[data-testid="stButton"] > button.primary {
        background: linear-gradient(135deg, #6d6ce8 0%, #8257e6 100%) !important;
        color: #ffffff !important;
        border: none !important;
    }
    /* Clear button: light gray */
    div[data-testid="stButton"] > button[kind="secondary"],
    div[data-testid="stButton"] > button[data-testid="baseButton-secondary"],
    div[data-testid="stButton"] > button.secondary {
        background: #eceef1 !important;
        color: #374151 !important;
        border: none !important;
    }

    /* ---------- Result card ---------- */
    .result-card {
        border-radius: 16px;
        padding: 24px 26px 22px 26px;
        margin-top: 26px;
        text-align: center;
        box-shadow: 0 3px 12px rgba(0, 0, 0, 0.05);
    }
    .result-positive {
        background: #e6f4ea;
    }
    .result-negative {
        background: #f7dbdf;
    }
    .result-sentiment {
        font-size: 1.5rem;
        font-weight: 800;
        margin-bottom: 16px;
    }
    .result-positive .result-sentiment {
        color: #157347;
    }
    .result-negative .result-sentiment {
        color: #9b1c31;
    }
    .result-divider {
        border: none !important;
        border-top: 1.5px solid rgba(0, 0, 0, 0.10) !important;
        background: transparent !important;
        margin: 0 0 16px 0 !important;
        height: 0 !important;
        opacity: 1 !important;
    }
    .result-confidence {
        font-size: 1.02rem;
        color: #374151;
        margin-bottom: 10px;
    }
    .result-positive .result-confidence {
        color: #14532d;
    }
    .result-negative .result-confidence {
        color: #9b1c31;
    }
    .result-confidence b {
        font-weight: 800;
    }
    .result-review {
        font-size: 0.98rem;
        color: #374151;
        word-break: break-word;
    }
    .result-positive .result-review {
        color: #14532d;
    }
    .result-negative .result-review {
        color: #9b1c31;
    }
    .result-review b {
        font-weight: 800;
    }

    /* ---------- Recent predictions ---------- */
    .recent-header {
        margin-top: 30px;
        font-size: 1.2rem;
        font-weight: 800;
        color: #1f2937;
        text-align: center;
        margin-bottom: 14px;
    }
    .recent-item {
        text-align: center;
        font-size: 0.82rem;
        color: #374151;
        margin-bottom: 6px;
        word-break: break-word;
    }
    .recent-empty {
        text-align: center;
        font-size: 0.85rem;
        color: #9ca3af;
    }

    /* ---------- Nav bar (website style) ---------- */
    div[data-testid="stHorizontalBlock"]:has([data-testid="stRadio"]) {
        justify-content: space-between !important;
        align-items: center !important;
        gap: 12px !important;
        flex-wrap: wrap !important;
        row-gap: 8px !important;
        width: calc(100% + 68px) !important;
        max-width: none !important;
        margin: -38px -34px 22px -34px !important;
        padding: 15px 28px !important;
        background: #ffffff !important;
        border-bottom: 1px solid #eceaf5 !important;
        border-radius: 24px 24px 0 0 !important;
    }
    .nav-brand {
        font-size: 1.06rem;
        font-weight: 800;
        color: #2b2b2b;
        white-space: nowrap;
        letter-spacing: -0.2px;
    }
    [data-testid="stRadio"] {
        margin: 0 !important;
    }
    [data-testid="stRadio"] [data-testid="stWidgetLabel"] {
        display: none !important;
    }
    [data-testid="stRadioGroup"] {
        justify-content: flex-end !important;
        gap: 2px !important;
        background: transparent !important;
        border: none !important;
        padding: 0 !important;
    }
    [data-testid="stRadioOption"] {
        display: flex !important;
        align-items: center !important;
        padding: 8px 14px !important;
        margin: 0 !important;
        border-radius: 8px !important;
        font-size: 0.95rem !important;
        font-weight: 600 !important;
        color: #5b5f73 !important;
        background: transparent !important;
        cursor: pointer !important;
        white-space: nowrap !important;
        transition: color 0.15s ease, background 0.15s ease !important;
    }
    [data-testid="stRadioOption"]:hover {
        color: #4c46a8 !important;
        background: #f4f3fc !important;
    }
    [data-testid="stRadioOption"]:has(input:checked) {
        color: #5b4bd6 !important;
        background: #efedfc !important;
        font-weight: 700 !important;
    }
    [data-testid="stRadioOption"] input[type="radio"] {
        position: absolute !important;
        opacity: 0 !important;
        width: 0 !important;
        height: 0 !important;
        margin: 0 !important;
    }
    [data-testid="stRadioOption"] > div > div:first-child {
        display: none !important;
    }

    /* ---------- Home page ---------- */
    .home-card {
        background: #f7f7fc;
        border: 1px solid #ecebf6;
        border-radius: 16px;
        padding: 26px 28px;
        margin-top: 10px;
    }
    .home-heading {
        font-size: 1.25rem;
        font-weight: 800;
        color: #1f2937;
        text-align: center;
        margin-bottom: 16px;
    }
    .home-card p {
        font-size: 0.99rem;
        line-height: 1.65;
        color: #4b5563;
        margin: 0 0 12px 0;
    }
    .home-card p:last-of-type {
        margin-bottom: 0;
    }
    .home-card ul {
        margin: 14px 0 0 0;
        padding-left: 20px;
    }
    .home-card li {
        font-size: 0.96rem;
        color: #4b5563;
        line-height: 1.75;
    }
    .home-card b {
        color: #4c1d95;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------- State ----------
if "review_text" not in st.session_state:
    st.session_state.review_text = ""
if "result" not in st.session_state:
    st.session_state.result = None
if "recent" not in st.session_state:
    st.session_state.recent = []

# ---------- Nav bar (website style) ----------
nav_brand, nav_links = st.columns([1, 1])
with nav_brand:
    st.markdown('<div class="nav-brand">✨ Amazon Sentiment</div>', unsafe_allow_html=True)
with nav_links:
    page = st.radio(
        "Navigation",
        ["Home", "Sentiment Predictions"],
        horizontal=True,
        label_visibility="collapsed",
        key="nav",
    )

# ---------- Header ----------
st.markdown('<div class="header-title">✨ Amazon Sentiment Analysis</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="header-subtitle">Analyze the emotion behind amazon reviews</div>',
    unsafe_allow_html=True,
)


def go_to_predictions():
    st.session_state.nav = "Sentiment Predictions"


if page == "Home":
    # ---------- Home page ----------
    st.markdown(
        """
        <div class="home-card">
            <div class="home-heading">What this app does</div>
            <p>This app reads an Amazon product review and tells you whether the review is
            <b>Positive</b> or <b>Negative</b>.</p>
            <p>It is very simple: paste any review into the text box, click
            <b>Analyze Sentiment</b>, and the answer appears right away with a confidence
            score, so you know how sure the model is.</p>
            <p>Each check is added to a short <b>Recent Predictions</b> list, so you can
            always look back at what you analyzed earlier.</p>
            <ul>
                <li>Works with any review text, short or long</li>
                <li>Shows the prediction and its confidence score</li>
                <li>Keeps your last 5 predictions for quick reference</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.button(
        "Try Sentiment Analysis",
        type="primary",
        on_click=go_to_predictions,
        key="cta_home",
    )

else:
    # ---------- Input ----------
    review = st.text_area(
        label="review",
        label_visibility="collapsed",
        value=st.session_state.review_text,
        placeholder="Enter your text here...",
        height=118,
    )

    # ---------- Buttons ----------
    col_analyze, col_clear = st.columns(2)
    with col_analyze:
        analyze_clicked = st.button("Analyze Sentiment", type="primary")
    with col_clear:
        clear_clicked = st.button("Clear", type="secondary")

    if clear_clicked:
        st.session_state.review_text = ""
        st.session_state.result = None
        st.rerun()

    if analyze_clicked:
        st.session_state.review_text = review
        if not review or not review.strip():
            st.warning("Please enter some text before analyzing.")
        else:
            try:
                model, vectorizer = load_model_and_vectorizer()
                cleaned = clean_text(review)
                features = vectorizer.transform([cleaned])
                prediction = model.predict(features)[0]
                # Confidence from predict_proba when available.
                if hasattr(model, "predict_proba"):
                    proba = model.predict_proba(features)[0]
                    classes = list(model.classes_)
                    idx = classes.index(prediction)
                    confidence = float(proba[idx])
                else:
                    confidence = 1.0
                label = "Positive" if int(prediction) == 1 else "Negative"
                st.session_state.result = {
                    "label": label,
                    "confidence": confidence,
                    "review": review.strip(),
                }
                st.session_state.recent.insert(
                    0,
                    {
                        "time": datetime.now().strftime("%I:%M:%S %p"),
                        "label": label,
                        "review": review.strip()[:30] + "...",
                    },
                )
                st.session_state.recent = st.session_state.recent[:5]
            except Exception as e:
                st.error(f"Prediction failed: {e}")

    # ---------- Result card ----------
    result = st.session_state.result
    if result is not None:
        if result["label"] == "Positive":
            card_class = "result-positive"
            emoji = "😊"
            sentiment_text = "Positive"
        else:
            card_class = "result-negative"
            emoji = "😔"
            sentiment_text = "Negative"
        confidence_pct = result["confidence"] * 100
        safe_text = html.escape(result["review"])
        st.markdown(
            f"""
            <div class="result-card {card_class}">
                <div class="result-sentiment">{emoji} {sentiment_text}</div>
                <hr class="result-divider">
                <div class="result-confidence">Confidence: <b>{confidence_pct:.1f}%</b></div>
                <div class="result-review"><b>Text:</b> "{safe_text}"</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ---------- Recent predictions ----------
    st.markdown('<div class="recent-header">Recent Predictions</div>', unsafe_allow_html=True)
    if st.session_state.recent:
        for item in st.session_state.recent:
            short = item["review"]
            st.markdown(
                f"""
                <div class="recent-item">
                    {item['time']} {item['label']}&quot;{html.escape(short)}&quot;
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.markdown('<div class="recent-empty">No predictions yet.</div>', unsafe_allow_html=True)
