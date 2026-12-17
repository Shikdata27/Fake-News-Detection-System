# ============================================
# AI NEWS VERIFICATION TERMINAL - FINAL VERSION
# ============================================

import pickle

import streamlit as st
from utils.model_helper import explain_prediction
from utils.source_checker import get_source_score

from fakenews.service.fetch import FetchError, fetch_article
from fakenews.service.pdf import PdfError, extract_pdf
from fakenews.text import detect_lang

# The model below was trained on 2015-2018 English articles. Under these limits it cannot say
# anything useful, so the app answers "inconclusive" instead of picking a side.
MIN_KNOWN_TERMS = 20
MIN_MARGIN = 0.5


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

st.markdown('<div class="subtitle">Legacy writing-style demo (deprecated)</div>', unsafe_allow_html=True)
st.warning("This old model compares writing style only. It does not check facts and must not be "
           "used to decide whether a story is true. Use app/streamlit_app.py for fact-check matching.")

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
        article = fetch_article(url)   # blocks internal addresses, checks redirects and status
    except FetchError as e:
        st.session_state.news_text = ""
        st.error(f"❌ Failed to load URL: {e}")
    else:
        text = article.text

        # SAVE INTO SESSION STATE
        st.session_state.news_text = text

        source_score = get_source_score(article.url)

        if source_score >= 90:
            trust_label = "Highly Trusted Source"
        elif source_score >= 70:
            trust_label = "Moderately Trusted Source"
        else:
            trust_label = "Unknown or low trust source"

        st.info(f"Publisher reputation: {source_score}/100 ({trust_label}). "
                "This says nothing about this particular article.")

        st.success("URL content loaded successfully")

        # Preview text
        st.text_area("Preview", text[:500], height=150)



# ============================================
# PDF SECTION
# ============================================

with col3:

    st.markdown("### 📄 Upload PDF")

    pdf = st.file_uploader("", type="pdf")

    # load a PDF once, when it is new: re-reading it on every rerun overwrote typed or URL text
    if pdf is not None and st.session_state.get("pdf_id") != pdf.file_id:

        st.session_state.pdf_id = pdf.file_id

        try:
            # the shared reader; this demo has always read the whole document
            text, _ = extract_pdf(pdf.getvalue(), max_bytes=None, max_pages=None, max_chars=None,
                                  min_chars=1)
        except PdfError as e:
            st.session_state.news_text = ""
            st.error(f"❌ Failed to read PDF: {e}")
        else:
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

    score = float(model.decision_function(vector)[0])

    reasons_inconclusive = []
    if detect_lang(text[:800]) != "en":
        reasons_inconclusive.append("the text is not recognised as English")
    if vector.nnz < MIN_KNOWN_TERMS:
        reasons_inconclusive.append(f"only {vector.nnz} terms are known to the model")
    if abs(score) < MIN_MARGIN:
        reasons_inconclusive.append("the model is close to its decision boundary")

    st.markdown("### 🧠 Result")

    if reasons_inconclusive:
        st.warning("Inconclusive: " + "; ".join(reasons_inconclusive) + ".")
    else:
        side = "FAKE" if prediction == 0 else "REAL"
        st.info(f"Writing style is closer to the articles labelled **{side}** in the old training "
                "data. This is not a fact check.")
        st.caption(f"Model margin {score:+.2f} (a distance from the decision boundary, "
                   "not a probability or a confidence percentage).")

        st.markdown("### 🔤 Text features (not evidence)")

        for reason in explain_prediction(text, vectorizer, model):
            st.write("•", reason)

elif analyze and st.session_state.news_text == "":

    st.warning("⚠ Please enter text or fetch URL first")


# ============================================
# METRICS
# ============================================

st.write("")
st.write("")

m1, m2 = st.columns(2)

m1.metric("Model", "Passive-Aggressive")
m2.metric("Vectorizer", "TF-IDF")
st.caption("No accuracy figure is shown: the test score on the original data was inflated by "
           "publisher datelines and duplicate articles (see research/01_leakage_audit.py).")


# ============================================
# FOOTER
# ============================================

st.write("")
st.write("")

st.caption("AI News Verification Terminal • legacy demo")