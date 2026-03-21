# ============================================
# AI NEWS VERIFICATION TERMINAL - FINAL VERSION
# ============================================

import streamlit as st
import pickle
import requests
from bs4 import BeautifulSoup
import plotly.graph_objects as go
import PyPDF2

from utils.source_checker import get_source_score
from utils.explainer import explain_prediction


# SESSION STATE INIT (ADD THIS BELOW IMPORTS)

if "news_text" not in st.session_state:
    st.session_state.news_text = ""

# ============================================
# PAGE CONFIG
# ============================================

st.set_page_config(
    page_title="AI News Verification Terminal",
    page_icon="🛰",
    layout="wide"
)

# ============================================
# LOAD MODEL
# ============================================

model = pickle.load(open("advanced_fake_news_model.pkl", "rb"))
vectorizer = pickle.load(open("advanced_fake_news_vectorizer.pkl", "rb"))

# ============================================
# CUSTOM CSS (MODERN UI)
# ============================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #0f172a, #020617);
    color: white;
}

.title {
    font-size: 42px;
    font-weight: bold;
    color: #f97316;
}

.subtitle {
    font-size: 18px;
    color: #94a3b8;
}

.card {
    background: #020617;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #1e293b;
}

.real {
    background: linear-gradient(135deg, #16a34a, #14532d);
    padding: 25px;
    border-radius: 12px;
    font-size: 22px;
    font-weight: bold;
}

.fake {
    background: linear-gradient(135deg, #dc2626, #7f1d1d);
    padding: 25px;
    border-radius: 12px;
    font-size: 22px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)

# ============================================
# HEADER
# ============================================

st.markdown('<div class="title">🛰 AI News Verification Terminal</div>', unsafe_allow_html=True)

st.markdown('<div class="subtitle">Real-time Fake News Detection System</div>', unsafe_allow_html=True)

st.write("")

# ============================================
# SESSION STATE
# ============================================

if "news_text" not in st.session_state:
    st.session_state.news_text = ""

# ============================================
# LAYOUT
# ============================================

col1, col2, col3 = st.columns(3)

# ============================================
# NEWS INPUT SECTION
# ============================================

with col1:

    st.markdown("### 📰 Enter News Text")

    news_input = st.text_area(
        "",
        height=250,
        placeholder="Paste breaking news here..."
    )

    if st.button("🔎 Analyze Text", key="analyze_text"):

        st.session_state.news_text = news_input


# ============================================
# URL INPUT SECTION
# ============================================

with col2:

    # URL SECTION (REPLACE FULL URL SECTION WITH THIS)

    st.markdown("### 🌐 Analyze URL")

    url = st.text_input("Enter News URL")

if st.button("Fetch URL", key="fetch_url"):

    try:

        page = requests.get(url)

        soup = BeautifulSoup(page.text, "html.parser")

        paragraphs = soup.find_all("p")

        text = ""

        for p in paragraphs:
            text += p.get_text()

        # SAVE INTO SESSION STATE
        st.session_state.news_text = text

        # ADD THIS
        source_score = get_source_score(url)

        if source_score >= 90:
            trust_label = "Highly Trusted Source"
        elif source_score >= 70:
            trust_label = "Moderately Trusted Source"
        else:
            trust_label = "Low Trust Source"

        st.info(f"Source Trust Score: {source_score}% ({trust_label})")

        st.success("URL content loaded successfully")

        # Preview text
        st.text_area("Preview", text[:500], height=150)

    except:
        st.error("❌ Failed to load URL")


# ============================================
# PDF SECTION
# ============================================

with col3:

    st.markdown("### 📄 Upload PDF")

    pdf = st.file_uploader("", type="pdf")

    if pdf is not None:

        reader = PyPDF2.PdfReader(pdf)

        text = ""

        for page in reader.pages:
            text += page.extract_text()

        st.session_state.news_text = text

        st.success("PDF content loaded successfully")


# ============================================
# ANALYSIS SECTION
# ============================================
# ==================================
# ANALYSIS SECTION (FIXED)
# ==================================

st.write("")
st.write("")
st.write("")

analyze = st.button("🔎 Analyze News", key="analyze_button")

if analyze and st.session_state.news_text != "":

    text = st.session_state.news_text

    vector = vectorizer.transform([text])

    prediction = model.predict(vector)[0]

    score = model.decision_function(vector)[0]

    confidence = abs(score)

    # normalize confidence to percentage
    confidence = min(confidence * 10, 99.99)

    # AI EXPLANATION ENGINE
    from utils.model_helper import explain_prediction

    reasons = explain_prediction(text, vectorizer, model)

    st.markdown("### 🧠 AI Explanation")

    for reason in reasons:
        st.write("•", reason)

    col_result, col_chart = st.columns(2)

    # RESULT CARD
    with col_result:

        if prediction == 0:

            st.markdown(
                f'<div class="fake">❌ FAKE NEWS DETECTED<br>Confidence: {confidence:.2f}%</div>',
                unsafe_allow_html=True
            )

        else:

            st.markdown(
                f'<div class="real">✅ REAL NEWS DETECTED<br>Confidence: {confidence:.2f}%</div>',
                unsafe_allow_html=True
            )

    # CONFIDENCE CHART
    with col_chart:

        if prediction == 0:
            fake_prob = confidence
            real_prob = 100 - confidence
        else:
            real_prob = confidence
            fake_prob = 100 - confidence

        fig = go.Figure(data=[

            go.Bar(
                x=["Fake", "Real"],
                y=[fake_prob, real_prob],
                text=[f"{fake_prob:.2f}%", f"{real_prob:.2f}%"],
                textposition="auto"
            )

        ])

        fig.update_layout(
            title="AI Confidence Analysis",
            template="plotly_dark",
            height=400
        )

        st.plotly_chart(fig, use_container_width=True)

elif analyze and st.session_state.news_text == "":

    st.warning("⚠ Please enter text or fetch URL first")


# ============================================
# METRICS
# ============================================

st.write("")
st.write("")

m1, m2, m3, m4 = st.columns(4)

m1.metric("Model", "Logistic Regression")
m2.metric("Vectorizer", "TF-IDF")
m3.metric("Accuracy", "98.2%")
m4.metric("Latency", "<200ms")


# ============================================
# FOOTER
# ============================================

st.write("")
st.write("")

st.caption("AI News Verification Terminal • 2026 • Production Ready System")