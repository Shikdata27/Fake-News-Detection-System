"""Fact-check assistant (English / Hindi UI).

    streamlit run app/streamlit_app.py

Evidence first: finds similar claims among ~90k published fact-checks, confirms with an NLI model
that they say the same thing, then adds source reputation and a (weak) writing-style signal.
It never declares content "real".
"""
from __future__ import annotations

import re

import streamlit as st

from fakenews.service.fetch import FetchError, fetch_article
from fakenews.service.pdf import PdfError, extract_pdf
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
        "a_debunked": "A fact-check of this claim rated it false",
        "a_true": "A fact-check of this claim rated it true",
        "a_mixed": "Fact-checks disagree",
        "a_inconclusive": "Inconclusive",
        "a_none": "No matching fact-check found",
        "evidence": "Fact-checks found",
        "similarity": "Topic similarity (not a probability)",
        "stance": {"same": "Same wording", "possible": "Possibly related fact-check",
                   "opposite": "May say the opposite", "unclear": "Unclear match",
                   "related": "Related topic only", "unverified": "Not checked"},
        "r_title": {"possible_match": "Possibly related fact-check",
                    "denial_detected": "Your text appears to dispute a claim",
                    "conflicting_text": "No verdict applied",
                    "rating_unclear": "No clear rating", "says_opposite": "Inconclusive",
                    "not_confirmed": "Inconclusive", "validator_unavailable": "Inconclusive"},
        "r_body": {
            "possible_match": "A fact-check below may be about your claim, but it could not be established that it is the same one. Compare the two before relying on its rating.",
            "denial_detected": "No verdict is applied to text that seems to deny or question a claim. Read the fact-checks below to see what each one checked.",
            "conflicting_text": "Your text contains the wording of a fact-checked claim, but another part of it may dispute that claim. Read the fact-check below.",
            "rating_unclear": "A fact-check of this claim exists, but its rating is neither clearly true nor false. Read it for the details.",
            "says_opposite": "Your text seems to say the opposite of a fact-checked claim. This does NOT mean your text is true.",
            "not_confirmed": "Fact-checks on a similar topic exist, but none was confirmed to be about your claim. This does NOT mean it is true or false.",
            "validator_unavailable": "The validation model is not working, so nothing could be compared with your text. Try again later.",
        },
        "style_score": "Style score {p:.2f}. This is not the probability that the text is false.",
        "read": "Read the fact-check",
        "rated": "Rated",
        "source": "Source",
        "src_trusted": "Established publisher", "src_flagged": "Flagged publisher",
        "src_unknown": "Unknown publisher", "src_fact_checker": "Fact-checking site",
        "style": "Writing-style signal",
        "band": {"low": "No style flag", "uncertain": "Uncertain", "elevated": "Style flag raised"},
        "toward_fake": "Wording linked to unreliable content",
        "toward_credible": "Wording linked to reliable content",
        "limits": "What this tool can and cannot do",
        "limits_body": (
            "- A verdict is shown only when your wording matches the checked claim. Other matches "
            "are **possibly related**: automated models chose them and **can be wrong**.\n"
            "- **No match does not mean true.** Coverage is incomplete, especially for regional "
            "languages and breaking news.\n"
            "- The writing-style signal is weak on unseen publishers (about 0.70 AUROC in our "
            "tests) and can only raise a flag.\n"
            "- Source reputation says nothing about a single article."),
        "body": {
            "matches_debunked_claim": "Your wording matches the checked claim. Read the fact-check below before sharing.",
            "matches_verified_true_claim": "Your wording matches the checked claim. Read the fact-check below for its context.",
            "mixed_evidence": "The same claim received different ratings; read the fact-checks below.",
            "no_fact_check_found": "This does NOT mean the content is true. Check the source and look for corroboration from other outlets.",
        },
        "cav": {
            "coverage": "Fact-check coverage is incomplete, especially for regional languages and very recent events.",
            "fact_checker_site": "This page is from a fact-checking site; it probably debunks a claim rather than making one.",
            "style_elevated": "The writing style resembles content from low-reliability publishers.",
            "text_too_short": "Text too short for a writing-style analysis.",
            "classifier_missing": "The writing-style model is not loaded.",
            "style_unsupported_language": "No writing-style analysis: it only supports English and Hindi.",
            "style_unrecognised_text": "No writing-style analysis: too many words are unknown to the model.",
            "validator_unavailable": "The validation model is not available, so no verdict can be given.",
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
        "a_debunked": "इस दावे की एक फ़ैक्ट-चेक ने इसे झूठा बताया है",
        "a_true": "इस दावे की एक फ़ैक्ट-चेक ने इसे सही बताया है",
        "a_mixed": "फ़ैक्ट-चेक एक-दूसरे से सहमत नहीं हैं",
        "a_inconclusive": "निर्णायक नहीं",
        "a_none": "कोई मिलता-जुलता फ़ैक्ट-चेक नहीं मिला",
        "evidence": "मिले हुए फ़ैक्ट-चेक",
        "similarity": "विषय की समानता (यह संभावना नहीं है)",
        "stance": {"same": "शब्द मिलते हैं", "possible": "संभवतः संबंधित फ़ैक्ट-चेक",
                   "opposite": "शायद उल्टा कहता है", "unclear": "मेल स्पष्ट नहीं",
                   "related": "केवल विषय मिलता है", "unverified": "जाँचा नहीं गया"},
        "r_title": {"possible_match": "संभवतः संबंधित फ़ैक्ट-चेक",
                    "denial_detected": "आपका टेक्स्ट किसी दावे को नकारता लगता है",
                    "conflicting_text": "कोई निर्णय लागू नहीं",
                    "rating_unclear": "रेटिंग स्पष्ट नहीं", "says_opposite": "निर्णायक नहीं",
                    "not_confirmed": "निर्णायक नहीं", "validator_unavailable": "निर्णायक नहीं"},
        "r_body": {
            "possible_match": "नीचे की कोई फ़ैक्ट-चेक आपके दावे के बारे में हो सकती है, पर यह तय नहीं हो सका कि दावा वही है। उसकी रेटिंग पर भरोसा करने से पहले दोनों को मिलाकर देखें।",
            "denial_detected": "जो टेक्स्ट किसी दावे को नकारता या उस पर सवाल करता लगे, उस पर कोई निर्णय लागू नहीं किया जाता। नीचे की फ़ैक्ट-चेक पढ़कर देखें कि हर एक ने क्या जाँचा।",
            "conflicting_text": "आपके टेक्स्ट में एक जाँचे गए दावे के शब्द हैं, पर इसका कोई और हिस्सा शायद उस दावे का विरोध करता है। नीचे की फ़ैक्ट-चेक पढ़ें।",
            "rating_unclear": "इस दावे की फ़ैक्ट-चेक मौजूद है, पर उसकी रेटिंग साफ़ तौर पर सही या झूठ नहीं है। विवरण के लिए उसे पढ़ें।",
            "says_opposite": "आपका टेक्स्ट एक जाँचे गए दावे से उल्टी बात कहता लगता है। इसका मतलब यह नहीं कि आपका टेक्स्ट सच है।",
            "not_confirmed": "मिलते-जुलते विषय पर फ़ैक्ट-चेक हैं, पर यह पक्का नहीं हुआ कि कोई आपके दावे के बारे में है। इसका मतलब यह नहीं कि यह सच है या झूठ।",
            "validator_unavailable": "सत्यापन मॉडल काम नहीं कर रहा, इसलिए आपके टेक्स्ट से मिलान नहीं हो सका। थोड़ी देर बाद फिर कोशिश करें।",
        },
        "style_score": "शैली स्कोर {p:.2f}। यह टेक्स्ट के झूठा होने की संभावना नहीं है।",
        "read": "फ़ैक्ट-चेक पढ़ें",
        "rated": "रेटिंग",
        "source": "स्रोत",
        "src_trusted": "स्थापित प्रकाशक", "src_flagged": "चिह्नित प्रकाशक",
        "src_unknown": "अज्ञात प्रकाशक", "src_fact_checker": "फ़ैक्ट-चेक साइट",
        "style": "लेखन-शैली संकेत",
        "band": {"low": "शैली पर कोई चेतावनी नहीं", "uncertain": "अनिश्चित", "elevated": "शैली पर चेतावनी"},
        "toward_fake": "अविश्वसनीय सामग्री से जुड़े शब्द",
        "toward_credible": "विश्वसनीय सामग्री से जुड़े शब्द",
        "limits": "यह टूल क्या कर सकता है और क्या नहीं",
        "limits_body": (
            "- निर्णय तभी दिखता है जब आपके शब्द जाँचे गए दावे से मिलते हैं। बाक़ी मिलान "
            "**संभवतः संबंधित** होते हैं: उन्हें स्वचालित मॉडल चुनते हैं और वे **ग़लत हो सकते हैं**।\n"
            "- **मेल न मिलने का मतलब सच नहीं है।** कवरेज अधूरा है, ख़ासकर क्षेत्रीय भाषाओं और "
            "ताज़ा ख़बरों में।\n"
            "- लेखन-शैली का संकेत नए प्रकाशकों पर कमज़ोर है (हमारे परीक्षण में लगभग 0.70 AUROC) "
            "और केवल चेतावनी दे सकता है।\n"
            "- स्रोत की प्रतिष्ठा किसी एक लेख के बारे में कुछ नहीं बताती।"),
        "body": {
            "matches_debunked_claim": "आपके शब्द जाँचे गए दावे से मिलते हैं। साझा करने से पहले नीचे की फ़ैक्ट-चेक पढ़ें।",
            "matches_verified_true_claim": "आपके शब्द जाँचे गए दावे से मिलते हैं। संदर्भ के लिए नीचे की फ़ैक्ट-चेक पढ़ें।",
            "mixed_evidence": "इसी दावे को अलग-अलग रेटिंग मिली है; नीचे के फ़ैक्ट-चेक पढ़ें।",
            "no_fact_check_found": "इसका मतलब यह नहीं कि सामग्री सच है। स्रोत जाँचें और दूसरे समाचार माध्यमों में पुष्टि खोजें।",
        },
        "cav": {
            "coverage": "फ़ैक्ट-चेक कवरेज अधूरा है, ख़ासकर क्षेत्रीय भाषाओं और बहुत ताज़ा घटनाओं में।",
            "fact_checker_site": "यह पेज फ़ैक्ट-चेक साइट का है; यह संभवतः किसी दावे का खंडन करता है, दावा नहीं करता।",
            "style_elevated": "लेखन-शैली कम विश्वसनीय प्रकाशकों की सामग्री जैसी है।",
            "text_too_short": "लेखन-शैली विश्लेषण के लिए टेक्स्ट बहुत छोटा है।",
            "classifier_missing": "लेखन-शैली मॉडल लोड नहीं है।",
            "style_unsupported_language": "लेखन-शैली विश्लेषण नहीं: यह केवल अंग्रेज़ी और हिंदी के लिए है।",
            "style_unrecognised_text": "लेखन-शैली विश्लेषण नहीं: बहुत से शब्द मॉडल के लिए अनजान हैं।",
            "validator_unavailable": "सत्यापन मॉडल उपलब्ध नहीं है, इसलिए कोई निर्णय नहीं दिया जा सकता।",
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
    v.warmup()
    return v


def md_escape(value: str) -> str:
    """Fact-check text comes from third parties: never let it become links or formatting."""
    return re.sub(r"([\\`*_{}\[\]()<>#+!|$~:-])", r"\\\1", value)


@st.cache_data(show_spinner=False)
def read_pdf(data: bytes) -> str:
    # the API's reader, so the same file gives the same result; uploads here have no 5 MB cap
    return extract_pdf(data, max_bytes=None)[0]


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
            text = read_pdf(pdf_val.getvalue())
    except FetchError as e:
        err = f"{t['fetch_fail']}: {e}"
    except PdfError:
        err = t["pdf_fail"]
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
            "inconclusive": ("a_inconclusive", st.info),
            "no_fact_check_found": ("a_none", st.info)}[res["assessment"]]
    reason = res["reason"]   # set only when the assessment is inconclusive
    head[1](t["r_body"][reason] if reason else t["body"][res["assessment"]],
            title=t["r_title"][reason] if reason else t[head[0]],
            icon={"a_debunked": ":material/gpp_bad:", "a_true": ":material/verified:",
                  "a_mixed": ":material/rule:", "a_inconclusive": ":material/help:",
                  "a_none": ":material/search_off:"}[head[0]])
    st.caption(f"{t['lang']}: {LANG_NAMES.get(res['language'], res['language'])}")

    if res["evidence"]:
        st.subheader(t["evidence"], anchor=False)
        for i, e in enumerate(res["evidence"]):
            with st.container(border=True):
                st.markdown(f"**{md_escape(e['claim'][:220])}**")
                with st.container(horizontal=True, vertical_alignment="center"):
                    same = e["stance"] == "same"
                    rating = (e["rating"] or e["verdict"]).strip()
                    st.badge(t["stance"][e["stance"]], color="blue" if same else "gray",
                             icon=":material/link:" if same else None)
                    # the rating belongs to the checked claim: colour it only if that is your claim
                    st.badge(f"{t['rated']}: {md_escape(rating[:48])}{'…' if len(rating) > 48 else ''}",
                             color="gray" if not same else "red" if e["verdict"] == "false" else
                             "green" if e["verdict"] == "true" else "orange")
                st.caption(" · ".join(filter(None, [
                    md_escape(e["publisher"]), e["date"][:10],
                    f"{t['similarity']}: {e['score']:.2f}"])))
                with st.container(horizontal=True, vertical_alignment="center"):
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
            st.caption(t["style_score"].format(p=c["p_fake"]))
        with st.expander(t["style"], icon=":material/text_fields:"):
            left, right = st.columns(2)
            left.markdown(f"**{t['toward_fake']}**\n\n" + "\n".join(f"- {w}" for w, _ in c["toward_fake"][:6]))
            right.markdown(f"**{t['toward_credible']}**\n\n" + "\n".join(f"- {w}" for w, _ in c["toward_credible"][:6]))

    for code in res["caveat_codes"]:
        st.caption(f":material/info: {t['cav'][code]}")

with st.expander(t["limits"], icon=":material/shield:"):
    st.markdown(t["limits_body"])
