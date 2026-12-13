"""Fact-check assistant (English / Hindi UI).

    streamlit run app/streamlit_app.py

Evidence first: matches the text against ~90k professionally fact-checked claims, then adds
source reputation and a (weak) writing-style signal. It never declares content "real".
"""
from __future__ import annotations

import streamlit as st

from fakenews.service.fetch import FetchError, fetch_article
from fakenews.service.pipeline import Verifier

MAX_CHARS = 20_000

T = {
    "en": {
        "title": "Fact-check assistant",
        "caption": "Check a claim, article, link or PDF against {n:,} published fact-checks "
                   "(Hindi, English and 50+ other languages).",
        "ui_lang": "Interface language",
        "input": "What do you want to check?",
        "modes": {"text": "Text", "url": "Link", "pdf": "PDF"},
        "text_label": "News text or claim",
        "text_ph": "Paste a forwarded message, headline or article here",
        "url_label": "Article link",
        "pdf_label": "PDF file",
        "check": "Check",
        "examples": "Try an example",
        "ex_hi": "Hindi claim", "ex_en": "English claim", "ex_ta": "Tamil claim",
        "empty": "Add some text, a link or a PDF first.",
        "working": "Checking against fact-checks...",
        "lang": "Detected language",
        "a_debunked": "Matches a claim that fact-checkers rated false",
        "a_true": "Matches a claim that fact-checkers rated true",
        "a_mixed": "Fact-checks disagree",
        "a_none": "No matching fact-check found",
        "evidence": "Matching fact-checks",
        "similarity": "Similarity",
        "read": "Read the fact-check",
        "rated": "Rated",
        "source": "Source",
        "src_trusted": "Established publisher", "src_flagged": "Flagged publisher",
        "src_unknown": "Unknown publisher", "src_fact_checker": "Fact-checking site",
        "style": "Writing-style signal",
        "band": {"low": "Low risk", "uncertain": "Uncertain", "elevated": "Elevated risk"},
        "toward_fake": "Wording linked to unreliable content",
        "toward_credible": "Wording linked to reliable content",
        "limits": "What this tool can and cannot do",
        "limits_body": (
            "- A match means a **similar claim was fact-checked**; read the linked article to "
            "confirm it is the same claim.\n"
            "- **No match does not mean true.** Coverage is incomplete, especially for regional "
            "languages and breaking news.\n"
            "- The writing-style signal is weak on unseen publishers (about 0.70 AUROC in our "
            "tests) and can only raise a flag.\n"
            "- Source reputation says nothing about a single article."),
        "body": {
            "matches_debunked_claim": "Check the matching fact-checks below and confirm they are the same claim before sharing.",
            "matches_verified_true_claim": "The matching fact-checks below rated a similar claim as true; confirm it is the same claim.",
            "mixed_evidence": "Similar claims received different ratings; read the fact-checks below.",
            "no_fact_check_found": "This does NOT mean the content is true. Check the source and look for corroboration from other outlets.",
        },
        "cav": {
            "coverage": "Fact-check coverage is incomplete, especially for regional languages and very recent events.",
            "fact_checker_site": "This page is from a fact-checking site; it probably debunks a claim rather than making one.",
            "style_elevated": "The writing style resembles content from low-reliability publishers.",
            "text_too_short": "Text too short for a writing-style analysis.",
            "classifier_missing": "The writing-style model is not loaded.",
        },
        "fetch_fail": "Could not read that link",
        "pdf_fail": "Could not read text from that PDF (scanned image?)",
    },
    "hi": {
        "title": "तथ्य-जाँच सहायक",
        "caption": "किसी दावे, लेख, लिंक या PDF को {n:,} प्रकाशित फ़ैक्ट-चेक से मिलाकर देखें "
                   "(हिंदी, अंग्रेज़ी और 50+ अन्य भाषाएँ)।",
        "ui_lang": "इंटरफ़ेस भाषा",
        "input": "आप क्या जाँचना चाहते हैं?",
        "modes": {"text": "टेक्स्ट", "url": "लिंक", "pdf": "PDF"},
        "text_label": "समाचार या दावा",
        "text_ph": "फ़ॉरवर्ड किया गया संदेश, शीर्षक या लेख यहाँ पेस्ट करें",
        "url_label": "लेख का लिंक",
        "pdf_label": "PDF फ़ाइल",
        "check": "जाँचें",
        "examples": "उदाहरण आज़माएँ",
        "ex_hi": "हिंदी दावा", "ex_en": "अंग्रेज़ी दावा", "ex_ta": "तमिल दावा",
        "empty": "पहले कुछ टेक्स्ट, लिंक या PDF जोड़ें।",
        "working": "फ़ैक्ट-चेक से मिलान हो रहा है...",
        "lang": "पहचानी गई भाषा",
        "a_debunked": "ऐसे दावे से मेल खाता है जिसे फ़ैक्ट-चेकर्स ने झूठा बताया",
        "a_true": "ऐसे दावे से मेल खाता है जिसे फ़ैक्ट-चेकर्स ने सही बताया",
        "a_mixed": "फ़ैक्ट-चेक एक-दूसरे से सहमत नहीं हैं",
        "a_none": "कोई मिलता-जुलता फ़ैक्ट-चेक नहीं मिला",
        "evidence": "मिलते-जुलते फ़ैक्ट-चेक",
        "similarity": "समानता",
        "read": "फ़ैक्ट-चेक पढ़ें",
        "rated": "रेटिंग",
        "source": "स्रोत",
        "src_trusted": "स्थापित प्रकाशक", "src_flagged": "चिह्नित प्रकाशक",
        "src_unknown": "अज्ञात प्रकाशक", "src_fact_checker": "फ़ैक्ट-चेक साइट",
        "style": "लेखन-शैली संकेत",
        "band": {"low": "कम जोखिम", "uncertain": "अनिश्चित", "elevated": "अधिक जोखिम"},
        "toward_fake": "अविश्वसनीय सामग्री से जुड़े शब्द",
        "toward_credible": "विश्वसनीय सामग्री से जुड़े शब्द",
        "limits": "यह टूल क्या कर सकता है और क्या नहीं",
        "limits_body": (
            "- मेल का मतलब है कि **मिलते-जुलते दावे की जाँच हुई है**; लिंक किया गया लेख पढ़कर "
            "पक्का करें कि दावा वही है।\n"
            "- **मेल न मिलने का मतलब सच नहीं है।** कवरेज अधूरा है, ख़ासकर क्षेत्रीय भाषाओं और "
            "ताज़ा ख़बरों में।\n"
            "- लेखन-शैली का संकेत नए प्रकाशकों पर कमज़ोर है (हमारे परीक्षण में लगभग 0.70 AUROC) "
            "और केवल चेतावनी दे सकता है।\n"
            "- स्रोत की प्रतिष्ठा किसी एक लेख के बारे में कुछ नहीं बताती।"),
        "body": {
            "matches_debunked_claim": "नीचे दिए फ़ैक्ट-चेक देखें और साझा करने से पहले पक्का करें कि दावा वही है।",
            "matches_verified_true_claim": "नीचे के फ़ैक्ट-चेक ने मिलते-जुलते दावे को सही बताया है; पक्का करें कि दावा वही है।",
            "mixed_evidence": "मिलते-जुलते दावों को अलग-अलग रेटिंग मिली है; नीचे के फ़ैक्ट-चेक पढ़ें।",
            "no_fact_check_found": "इसका मतलब यह नहीं कि सामग्री सच है। स्रोत जाँचें और दूसरे समाचार माध्यमों में पुष्टि खोजें।",
        },
        "cav": {
            "coverage": "फ़ैक्ट-चेक कवरेज अधूरा है, ख़ासकर क्षेत्रीय भाषाओं और बहुत ताज़ा घटनाओं में।",
            "fact_checker_site": "यह पेज फ़ैक्ट-चेक साइट का है; यह संभवतः किसी दावे का खंडन करता है, दावा नहीं करता।",
            "style_elevated": "लेखन-शैली कम विश्वसनीय प्रकाशकों की सामग्री जैसी है।",
            "text_too_short": "लेखन-शैली विश्लेषण के लिए टेक्स्ट बहुत छोटा है।",
            "classifier_missing": "लेखन-शैली मॉडल लोड नहीं है।",
        },
        "fetch_fail": "वह लिंक नहीं पढ़ा जा सका",
        "pdf_fail": "इस PDF से टेक्स्ट नहीं निकल सका (स्कैन की हुई छवि?)",
    },
}
EXAMPLES = {
    "ex_hi": "वायरल वीडियो में दावा किया गया है कि कुंभ मेले में भगदड़ मचने से सैकड़ों लोगों की मौत "
             "हो गई। इस वीडियो को सोशल मीडिया पर तेजी से शेयर किया जा रहा है।",
    "ex_en": "Drinking hot water every 15 minutes kills the coronavirus, according to a viral "
             "WhatsApp message circulating widely across India.",
    "ex_ta": "5G கோபுரங்கள் கொரோனா வைரஸை பரப்புகின்றன என்று சமூக வலைதளங்களில் தகவல் பரவி வருகிறது.",
}
LANG_NAMES = {"en": "English", "hi": "हिन्दी", "ta": "தமிழ்", "te": "తెలుగు", "bn": "বাংলা",
              "mr": "मराठी", "gu": "ગુજરાતી", "kn": "ಕನ್ನಡ", "ml": "മലയാളം", "ur": "اردو",
              "pa": "ਪੰਜਾਬੀ", "ne": "नेपाली"}

st.set_page_config(page_title="Fact-check assistant | तथ्य-जाँच सहायक", page_icon=":material/fact_check:",
                   layout="centered")


@st.cache_resource(show_spinner="Loading fact-check index and models (first start only)...")
def get_verifier() -> Verifier:
    v = Verifier()
    v.index.warmup()
    return v


@st.cache_data(show_spinner=False)
def read_pdf(data: bytes) -> str:
    from io import BytesIO

    from pypdf import PdfReader

    reader = PdfReader(BytesIO(data))
    return " ".join((p.extract_text() or "") for p in reader.pages[:30])[:MAX_CHARS]


st.session_state.setdefault("ui", "en")
st.session_state.setdefault("result", None)
st.session_state.setdefault("text_in", "")

ui = st.segmented_control("Language / भाषा", ["en", "hi"], default=st.session_state["ui"],
                          format_func=lambda c: {"en": "English", "hi": "हिन्दी"}[c], key="ui_pick",
                          selection_mode="single") or "en"
st.session_state["ui"] = ui
t = T[ui]

st.title(t["title"], anchor=False)
verifier = get_verifier()
st.caption(t["caption"].format(n=len(verifier.index.meta)))


def _set_example(key: str) -> None:
    st.session_state["text_in"] = EXAMPLES[key]
    st.session_state["mode"] = "text"


mode = st.segmented_control(t["input"], list(t["modes"]), default="text", key="mode",
                            format_func=lambda m: t["modes"][m]) or "text"

with st.form("check_form", border=False):
    text_val = url_val = pdf_val = None
    if mode == "text":
        text_val = st.text_area(t["text_label"], key="text_in", height=160,
                                placeholder=t["text_ph"], max_chars=MAX_CHARS)
    elif mode == "url":
        url_val = st.text_input(t["url_label"], placeholder="https://", key="url_in")
    else:
        pdf_val = st.file_uploader(t["pdf_label"], type="pdf")
    submitted = st.form_submit_button(t["check"], type="primary", icon=":material/search:")

with st.container(horizontal=True, vertical_alignment="center"):
    st.caption(t["examples"])
    for k in EXAMPLES:
        st.button(t[k], key=f"btn_{k}", on_click=_set_example, args=(k,), type="tertiary")

if submitted:
    text, title, url, err = "", "", None, None
    try:
        if mode == "text":
            text = (text_val or "").strip()
        elif mode == "url":
            if url_val:
                art = fetch_article(url_val.strip())
                text, title, url = art.text[:MAX_CHARS], art.title, art.url
        elif pdf_val is not None:
            text = read_pdf(pdf_val.getvalue()).strip()
            if len(text) < 40:
                err = t["pdf_fail"]
    except FetchError as e:
        err = f"{t['fetch_fail']}: {e}"
    if err:
        st.error(err, title=t["check"])
        st.session_state["result"] = None
    elif not text:
        st.warning(t["empty"])
        st.session_state["result"] = None
    else:
        with st.spinner(t["working"]):
            st.session_state["result"] = verifier.verify(text, url=url, title=title).to_dict()

res = st.session_state["result"]
if res:
    head = {"matches_debunked_claim": ("a_debunked", st.error),
            "matches_verified_true_claim": ("a_true", st.success),
            "mixed_evidence": ("a_mixed", st.warning),
            "no_fact_check_found": ("a_none", st.info)}[res["assessment"]]
    head[1](t["body"][res["assessment"]], title=t[head[0]],
            icon={"a_debunked": ":material/gpp_bad:", "a_true": ":material/verified:",
                  "a_mixed": ":material/rule:", "a_none": ":material/search_off:"}[head[0]])
    st.caption(f"{t['lang']}: {LANG_NAMES.get(res['language'], res['language'])}")

    if res["evidence"]:
        st.subheader(t["evidence"], anchor=False)
        for i, e in enumerate(res["evidence"]):
            with st.container(border=True):
                st.markdown(f"**{e['claim'][:220]}**")
                with st.container(horizontal=True, vertical_alignment="center"):
                    rating = (e["rating"] or e["verdict"]).strip()
                    st.badge(f"{t['rated']}: {rating[:48]}{'…' if len(rating) > 48 else ''}",
                             color="red" if e["verdict"] == "false" else
                             "green" if e["verdict"] == "true" else "orange")
                    st.caption(f"{e['publisher']} · {t['similarity']} {e['score']:.2f}")
                    if e["url"].startswith(("http://", "https://")):
                        st.link_button(t["read"], e["url"], icon=":material/open_in_new:",
                                       key=f"ev_{i}", type="tertiary")

    cols = st.columns(2)
    if res["source"]:
        s = res["source"]
        with cols[0].container(border=True, height="stretch"):
            st.metric(t["source"], t[f"src_{s['label']}"] if f"src_{s['label']}" in t else s["label"],
                      help=s["note"])
            st.caption(f"{s['host'] or ''}" + (f" · {s['score']}/100" if s["score"] is not None else ""))
    c = res["classifier"]
    if c:
        with cols[1].container(border=True, height="stretch"):
            st.metric(t["style"], t["band"][c["band"]], help=c["note"])
            st.caption(f"p = {c['p_fake']:.2f}")
        with st.expander(t["style"], icon=":material/text_fields:"):
            left, right = st.columns(2)
            left.markdown(f"**{t['toward_fake']}**\n\n" + "\n".join(f"- {w}" for w, _ in c["toward_fake"][:6]))
            right.markdown(f"**{t['toward_credible']}**\n\n" + "\n".join(f"- {w}" for w, _ in c["toward_credible"][:6]))

    for code in res["caveat_codes"]:
        st.caption(f":material/info: {t['cav'][code]}")

with st.expander(t["limits"], icon=":material/shield:"):
    st.markdown(t["limits_body"])
