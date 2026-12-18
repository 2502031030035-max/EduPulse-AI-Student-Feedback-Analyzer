import re
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# -------------------------------------------------
# PAGE CONFIGURATION
# -------------------------------------------------
st.set_page_config(
    page_title="EduPulse | Student Feedback Intelligence",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "sentiment_model.joblib"
DATA_PATH = ROOT / "data" / "feedback.csv"

# -------------------------------------------------
# MODERN UI THEME
# -------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp {
        background: #f5f7fc;
    }
    [data-testid="stHeader"] {
        background: rgba(245,247,252,0.92);
    }
    .block-container {
        max-width: 1450px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    [data-testid="stSidebar"] {
        background: #111b35;
    }
    [data-testid="stSidebar"] * {
        color: #edf2ff !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        background: rgba(255,255,255,0.055);
        border-radius: 10px;
        padding: 8px 12px;
        margin-bottom: 5px;
    }
    .brand {
        font-family: 'Manrope', sans-serif;
        font-size: 1.35rem;
        font-weight: 800;
        color: #ffffff;
        letter-spacing: -0.5px;
        margin-bottom: 2px;
    }
    .brand-sub {
        color: #9eaccb;
        font-size: 0.78rem;
        margin-bottom: 1.6rem;
    }
    .hero {
        background: linear-gradient(115deg, #17264b 0%, #263e78 58%, #4968b5 100%);
        border-radius: 22px;
        padding: 30px 34px;
        color: white;
        margin-bottom: 24px;
        box-shadow: 0 12px 32px rgba(35,55,105,0.15);
    }
    .hero-kicker {
        color: #c4d3ff;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 1.5px;
        text-transform: uppercase;
    }
    .hero-title {
        color: white;
        font-family: 'Manrope', sans-serif;
        font-size: 2rem;
        font-weight: 800;
        margin: 8px 0;
    }
    .hero-copy {
        color: #e0e8ff;
        font-size: 0.98rem;
        max-width: 760px;
        margin-bottom: 0;
    }
    .metric-card {
        background: #ffffff;
        border: 1px solid #e8ecf5;
        border-radius: 17px;
        padding: 19px 20px;
        min-height: 125px;
        box-shadow: 0 5px 18px rgba(25,42,80,0.045);
    }
    .metric-label {
        color: #74809a;
        font-size: 0.82rem;
        font-weight: 600;
    }
    .metric-value {
        color: #17264b;
        font-family: 'Manrope', sans-serif;
        font-size: 1.9rem;
        font-weight: 800;
        margin-top: 8px;
        line-height: 1.2;
    }
    .metric-note {
        color: #8b96aa;
        font-size: 0.76rem;
        margin-top: 5px;
    }
    .section-title {
        color: #17264b;
        font-family: 'Manrope', sans-serif;
        font-size: 1.15rem;
        font-weight: 800;
        margin: 8px 0 4px 0;
    }
    .section-subtitle {
        color: #8290a8;
        font-size: 0.84rem;
        margin-bottom: 14px;
    }
    .panel {
        background: white;
        border: 1px solid #e8ecf5;
        border-radius: 17px;
        padding: 20px 22px;
        box-shadow: 0 5px 18px rgba(25,42,80,0.04);
    }
    .pill {
        display: inline-block;
        padding: 6px 11px;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 700;
        background: #e9efff;
        color: #3454a4;
    }
    .positive { color: #12805c; font-weight: 700; }
    .negative { color: #d14e59; font-weight: 700; }
    .neutral { color: #a87918; font-weight: 700; }
    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #e8ecf5;
        border-radius: 15px;
        padding: 14px 16px;
        box-shadow: 0 5px 18px rgba(25,42,80,0.04);
    }
    div.stButton > button[kind="primary"] {
        background: #3457b2;
        border: 0;
        border-radius: 10px;
        padding: 0.62rem 1.2rem;
        font-weight: 700;
    }
    div.stButton > button[kind="primary"]:hover {
        background: #264594;
        border: 0;
    }
    div[data-testid="stFileUploader"] {
        background: #ffffff;
        border: 1px solid #d8e1f0;
        border-radius: 14px;
        padding: 12px;
    }
    /* Make the feedback input area light, with readable dark text. */
    [data-testid="stTextArea"] textarea,
    [data-testid="stTextInput"] input,
    [data-testid="stNumberInput"] input {
        background: #ffffff !important;
        color: #17264b !important;
        -webkit-text-fill-color: #17264b !important;
        border: 1px solid #cbd6e8 !important;
        border-radius: 10px !important;
    }
    [data-testid="stTextArea"] textarea::placeholder,
    [data-testid="stTextInput"] input::placeholder {
        color: #77839a !important;
        -webkit-text-fill-color: #77839a !important;
        opacity: 1 !important;
    }
    [data-testid="stTextArea"] label,
    [data-testid="stFileUploader"] label,
    [data-testid="stSelectbox"] label {
        color: #263653 !important;
        font-weight: 700 !important;
    }
    /* Give the CSV drop zone a soft blue surface instead of a dark block. */
    [data-testid="stFileUploaderDropzone"] {
        background: #f1f5ff !important;
        border: 1px dashed #9aafd9 !important;
        border-radius: 10px !important;
    }
    [data-testid="stFileUploaderDropzone"] button {
        background: #3457b2 !important;
        color: #ffffff !important;
        border: 0 !important;
    }
    [data-testid="stFileUploaderDropzone"] button * {
        color: #ffffff !important;
    }
    [data-testid="stFileUploaderDropzone"] p,
    [data-testid="stFileUploaderDropzone"] small,
    [data-testid="stFileUploaderDropzone"] span {
        color: #344563 !important;
        -webkit-text-fill-color: #344563 !important;
    }
    /* A distinct, softer teal-blue banner for the About Project page. */
    .about-hero {
        background: linear-gradient(115deg, #174b62 0%, #246b7a 55%, #438b91 100%);
    }

    /* -------------------------------------------------
       GLOBAL MAIN-AREA TEXT FIX
       Force readable dark text on the light content area.
       The selectors cover Streamlit DOM variations.
    ------------------------------------------------- */
    [data-testid="stAppViewContainer"] [data-testid="stMain"],
    [data-testid="stAppViewContainer"] [data-testid="stMain"] *,
    [data-testid="stAppViewContainer"] .main,
    [data-testid="stAppViewContainer"] .main * {
        color: #263653 !important;
    }

    /* Keep headings and normal body text a little darker. */
    [data-testid="stAppViewContainer"] [data-testid="stMain"] h1,
    [data-testid="stAppViewContainer"] [data-testid="stMain"] h2,
    [data-testid="stAppViewContainer"] [data-testid="stMain"] h3,
    [data-testid="stAppViewContainer"] [data-testid="stMain"] h4,
    [data-testid="stAppViewContainer"] .main h1,
    [data-testid="stAppViewContainer"] .main h2,
    [data-testid="stAppViewContainer"] .main h3,
    [data-testid="stAppViewContainer"] .main h4 {
        color: #17264b !important;
    }

    /* Preserve the white typography in blue hero banners. */
    [data-testid="stAppViewContainer"] .hero,
    [data-testid="stAppViewContainer"] .hero * {
        color: #ffffff !important;
    }
    [data-testid="stAppViewContainer"] .hero .hero-kicker {
        color: #c4d3ff !important;
    }
    [data-testid="stAppViewContainer"] .hero .hero-copy {
        color: #e0e8ff !important;
    }

    /* Inputs and upload controls: readable labels and typed text. */
    [data-testid="stAppViewContainer"] input,
    [data-testid="stAppViewContainer"] textarea,
    [data-testid="stAppViewContainer"] [data-testid="stFileUploader"] label,
    [data-testid="stAppViewContainer"] [data-testid="stFileUploader"] small,
    [data-testid="stAppViewContainer"] [data-testid="stFileUploaderDropzone"] p,
    [data-testid="stAppViewContainer"] [data-testid="stFileUploaderDropzone"] small {
        color: #263653 !important;
        -webkit-text-fill-color: #263653 !important;
    }

    /* Keep primary action buttons white on blue. */
    [data-testid="stAppViewContainer"] button[kind="primary"],
    [data-testid="stAppViewContainer"] button[kind="primary"] * {
        color: #ffffff !important;
    }

    /* Sidebar retains its dark background and light typography. */
    [data-testid="stSidebar"],
    [data-testid="stSidebar"] * {
        color: #edf2ff !important;
    }

    footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)

# -------------------------------------------------
# MODEL + DATA HELPERS
# -------------------------------------------------
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        try:
            from train_model import train
            train()
        except Exception as exc:
            raise RuntimeError(
                "Model file is missing and automatic training failed. "
                "Run: python train_model.py"
            ) from exc

    saved = joblib.load(MODEL_PATH)
    if isinstance(saved, dict):
        if "model" not in saved:
            raise ValueError(
                "The saved model file does not contain the expected 'model' key."
            )
        return saved["model"], saved.get("test_accuracy")
    return saved, None


def clean_text(value):
    return re.sub(r"\s+", " ", str(value)).strip()


def predict_one(model, text):
    cleaned = clean_text(text)
    if len(cleaned) < 4:
        return None
    prediction = model.predict([cleaned])[0]
    probabilities = model.predict_proba([cleaned])[0]
    classes = list(model.classes_)
    probability_map = {
        str(label): float(prob)
        for label, prob in zip(classes, probabilities)
    }
    return prediction, probability_map


def metric_card(label, value, note, icon):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{icon} &nbsp; {label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def load_dataset():
    if not DATA_PATH.exists():
        return None
    return pd.read_csv(DATA_PATH)


# -------------------------------------------------
# LOAD MODEL
# -------------------------------------------------
try:
    model, test_accuracy = load_model()
except Exception as error:
    st.error(str(error))
    st.info("Check that train_model.py and data/feedback.csv are in the project folder.")
    st.stop()

# -------------------------------------------------
# SIDEBAR NAVIGATION
# -------------------------------------------------
with st.sidebar:
    st.markdown('<div class="brand">EduPulse AI</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="brand-sub">STUDENT FEEDBACK INTELLIGENCE</div>',
        unsafe_allow_html=True,
    )
    st.markdown("**WORKSPACE**")
    page = st.radio(
        "Navigation",
        ["Overview", "Analyze Feedback", "Bulk CSV Analysis", "About Project"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("**MODEL STATUS**")
    st.success("Machine learning model loaded")
    st.caption("TF-IDF + Logistic Regression")
    st.markdown("---")
    st.caption("Academic project • NLP application")

# -------------------------------------------------
# OVERVIEW DASHBOARD
# -------------------------------------------------
if page == "Overview":
    st.markdown(
        """
        <div class="hero">
            <div class="hero-kicker">SMART CAMPUS • FEEDBACK ANALYTICS</div>
            <div class="hero-title">Understand every student voice.</div>
            <p class="hero-copy">
                Turn written student feedback into clear sentiment insights.
                Explore the dataset, identify sentiment patterns and analyze
                new feedback using machine learning.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        df = load_dataset()
    except Exception as exc:
        df = None
        st.error(f"Could not read the dataset: {exc}")

    if df is not None and "feedback" in df.columns:
        feedback_series = df["feedback"].fillna("").astype(str)
        valid_df = df[feedback_series.str.strip().str.len() >= 4].copy()
        total = len(valid_df)

        if "sentiment" in valid_df.columns:
            counts = (
                valid_df["sentiment"]
                .astype(str)
                .str.strip()
                .str.title()
                .value_counts()
            )
            positive = int(counts.get("Positive", 0))
            negative = int(counts.get("Negative", 0))
            neutral = int(counts.get("Neutral", 0))
            labeled = int(valid_df["sentiment"].notna().sum())
        else:
            positive = negative = neutral = 0
            labeled = 0

        st.markdown('<div class="section-title">Dataset at a glance</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-subtitle">Summary of the labeled feedback records in your training dataset.</div>',
            unsafe_allow_html=True,
        )

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            metric_card("Total feedback", f"{total:,}", "Valid text records", "🗂️")
        with c2:
            metric_card("Positive", f"{positive:,}", "Labeled positive records", "😊")
        with c3:
            metric_card("Negative", f"{negative:,}", "Labeled negative records", "☹️")
        with c4:
            metric_card("Neutral", f"{neutral:,}", "Labeled neutral records", "😐")

        st.write("")
        left, right = st.columns([1.15, 0.85], gap="large")

        with left:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown("**Sentiment distribution**")
            if positive + negative + neutral > 0:
                chart_df = pd.DataFrame(
                    {"Number of records": [positive, negative, neutral]},
                    index=["Positive", "Negative", "Neutral"],
                )
                st.bar_chart(chart_df, use_container_width=True)
            else:
                st.info("No sentiment labels found in the dataset.")
            st.markdown("</div>", unsafe_allow_html=True)

        with right:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown("**Dataset balance**")
            total_labeled = positive + negative + neutral
            if total_labeled:
                text_colors = {
                    "Positive": "#16A34A",
                    "Negative": "#EF4444",
                    "Neutral": "#F59E0B",
                }

                for label, count in [
                    ("Positive", positive),
                    ("Negative", negative),
                    ("Neutral", neutral),
                ]:
                    pct = count / total_labeled * 100
                    st.markdown(
                        f'<p style="color:{text_colors[label]}; font-weight:bold;">'
                        f'{label} — {count} ({pct:.1f}%)</p>',
                        unsafe_allow_html=True,
                    )
                    st.progress(pct / 100)
            else:
                st.info("Sentiment distribution is not available.")
            st.markdown("</div>", unsafe_allow_html=True)

        st.write("")
        a, b = st.columns(2)
        with a:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown("**Model information**")
            st.write("Algorithm: TF-IDF + Logistic Regression")
            st.write("Task: Three-class sentiment classification")
            st.write("Classes: Positive • Negative • Neutral")
            if test_accuracy is not None:
                st.write(f"Saved test accuracy: **{test_accuracy:.1%}**")
                st.caption(
                    "This is the score saved during training. Repeated or very similar "
                    "templates in a dataset can make a random test score optimistic."
                )
            else:
                st.info("No test accuracy value was saved with this model.")
            st.markdown("</div>", unsafe_allow_html=True)
        with b:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown("**Quick actions**")
            st.write("Use the navigation menu to:")
            st.write("• Analyze one feedback comment")
            st.write("• Upload a CSV and classify many comments")
            st.write("• Download the analyzed results")
            st.markdown("</div>", unsafe_allow_html=True)

        st.write("")
        st.markdown('<div class="section-title">Recent dataset records</div>', unsafe_allow_html=True)
        display_cols = [c for c in ["feedback", "sentiment"] if c in valid_df.columns]
        st.dataframe(valid_df[display_cols].tail(8), use_container_width=True, hide_index=True)
    else:
        st.warning(
            "Dataset not found or the required 'feedback' column is missing. "
            "Check data/feedback.csv."
        )

# -------------------------------------------------
# SINGLE FEEDBACK ANALYSIS
# -------------------------------------------------
elif page == "Analyze Feedback":
    st.markdown(
        """
        <div class="hero">
            <div class="hero-kicker">INDIVIDUAL ANALYSIS</div>
            <div class="hero-title">Analyze student feedback</div>
            <p class="hero-copy">Enter a comment and let the trained model identify its sentiment.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        feedback_text = st.text_area(
            "Student feedback",
            placeholder="Example: The practical sessions are helpful and the instructor explains every topic clearly.",
            height=150,
        )
        analyze_clicked = st.button("✨ Analyze sentiment", type="primary")

    if analyze_clicked:
        result = predict_one(model, feedback_text)
        if result is None:
            st.warning("Please enter at least 4 characters of meaningful feedback.")
        else:
            prediction, probability_map = result
            confidence = probability_map.get(str(prediction), 0.0)
            st.markdown("### Analysis result")
            sentiment_colors = {
                "Positive": "#16A34A",
                "Negative": "#EF4444",
                "Neutral": "#F59E0B",
            }
            sentiment_emojis = {"Positive": "😊", "Negative": "☹️", "Neutral": "😐"}
            prediction_color = sentiment_colors.get(str(prediction), "#17264b")

            col1, col2 = st.columns(2)
            with col1:
                st.markdown(
                    f'<div style="background:#ffffff; border:1px solid #e8ecf5; border-radius:15px; padding:14px 16px; min-height:91px;">'
                    f'<div style="color:#74809a; font-size:0.82rem; font-weight:600;">Predicted sentiment</div>'
                    f'<div style="color:{prediction_color}; font-size:1.65rem; font-weight:800; margin-top:8px;">{sentiment_emojis.get(str(prediction), "")} {prediction}</div></div>',
                    unsafe_allow_html=True,
                )
            with col2:
                st.markdown(
                    f'<div style="background:#ffffff; border:1px solid #e8ecf5; border-radius:15px; padding:14px 16px; min-height:91px;">'
                    f'<div style="color:#74809a; font-size:0.82rem; font-weight:600;">Model confidence</div>'
                    f'<div style="color:{prediction_color}; font-size:1.65rem; font-weight:800; margin-top:8px;">{confidence:.1%}</div></div>',
                    unsafe_allow_html=True,
                )

            status_messages = {
                "Positive": "Positive feedback detected.",
                "Negative": "Negative feedback detected. This comment may need attention.",
                "Neutral": "Neutral feedback detected.",
            }
            st.markdown(
                f'<div style="background:{prediction_color}18; border-left:5px solid {prediction_color}; border-radius:9px; padding:13px 16px; margin:12px 0; color:{prediction_color}; font-weight:700;">'
                f'{sentiment_emojis.get(str(prediction), "")} {status_messages.get(str(prediction), str(prediction))}</div>',
                unsafe_allow_html=True,
            )

            st.markdown("**Class probability breakdown**")
            for label in ["Positive", "Negative", "Neutral"]:
                probability = probability_map.get(label, 0.0)
                label_color = sentiment_colors[label]
                st.markdown(
                    f'<p style="color:{label_color}; font-weight:700; margin-bottom:5px;">{label}: {probability:.1%}</p>',
                    unsafe_allow_html=True,
                )
                st.progress(probability)

            st.caption(
                "Confidence is the model's estimated probability, not a guarantee "
                "that the prediction is correct."
            )

# -------------------------------------------------
# BULK CSV ANALYSIS
# -------------------------------------------------
elif page == "Bulk CSV Analysis":
    st.markdown(
        """
        <div class="hero">
            <div class="hero-kicker">BATCH PROCESSING</div>
            <div class="hero-title">Analyze feedback in bulk</div>
            <p class="hero-copy">Upload a CSV file, select its feedback column, classify comments and export the results.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])

    if uploaded_file is not None:
        try:
            upload_df = pd.read_csv(uploaded_file)
            st.markdown("**File preview**")
            st.dataframe(upload_df.head(8), use_container_width=True, hide_index=True)

            text_columns = upload_df.select_dtypes(
                include=["object", "string"]
            ).columns.tolist()

            if not text_columns:
                st.error("No text columns were found in this CSV.")
            else:
                selected_column = st.selectbox(
                    "Select the column containing student feedback",
                    text_columns,
                )

                if st.button("🚀 Run bulk analysis", type="primary"):
                    feedback_values = upload_df[selected_column].fillna("").astype(str)
                    valid_mask = feedback_values.str.strip().str.len() >= 4

                    if not valid_mask.any():
                        st.warning("No valid feedback entries were found.")
                    else:
                        clean_values = feedback_values[valid_mask].map(clean_text).tolist()
                        predictions = model.predict(clean_values)
                        probabilities = model.predict_proba(clean_values)

                        result_df = upload_df.loc[valid_mask].copy()
                        result_df["Predicted Sentiment"] = predictions
                        result_df["Confidence"] = probabilities.max(axis=1).round(4)

                        counts = pd.Series(predictions).value_counts()
                        positive = int(counts.get("Positive", 0))
                        negative = int(counts.get("Negative", 0))
                        neutral = int(counts.get("Neutral", 0))

                        st.success(f"Successfully analyzed {len(result_df)} feedback records.")
                        c1, c2, c3, c4 = st.columns(4)
                        c1.metric("Total analyzed", len(result_df))
                        c2.metric("Positive", positive)
                        c3.metric("Negative", negative)
                        c4.metric("Neutral", neutral)

                        st.markdown("### Analysis results")
                        st.dataframe(result_df, use_container_width=True, hide_index=True)

                        csv_bytes = result_df.to_csv(index=False).encode("utf-8")
                        st.download_button(
                            "⬇️ Download analyzed CSV",
                            data=csv_bytes,
                            file_name="student_feedback_analysis.csv",
                            mime="text/csv",
                            type="primary",
                        )
        except Exception as exc:
            st.error(f"Could not process this CSV: {exc}")

# -------------------------------------------------
# ABOUT PROJECT
# -------------------------------------------------
elif page == "About Project":
    st.markdown(
        """
        <div class="hero about-hero">
            <div class="hero-kicker">PROJECT INFORMATION</div>
            <div class="hero-title">AI Student Feedback Analyzer</div>
            <p class="hero-copy">A machine-learning application that classifies student comments into Positive, Negative and Neutral sentiment categories.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("### Technology stack")
        st.markdown(
            """
            - **Python** — application programming
            - **Streamlit** — interactive web interface
            - **Pandas** — dataset handling
            - **Scikit-learn** — machine learning
            - **TF-IDF** — text feature extraction
            - **Logistic Regression** — sentiment classifier
            - **Joblib** — saving and loading the trained model
            """
        )
    with right:
        st.markdown("### How the system works")
        st.markdown(
            """
            1. Student feedback is entered or uploaded.
            2. Text is cleaned and normalized.
            3. TF-IDF converts text into numerical features.
            4. Logistic Regression predicts sentiment.
            5. The application displays results and confidence.
            6. Bulk results can be downloaded as a CSV file.
            """
        )

    st.info(
        "This is an academic demonstration. Model confidence is not a guarantee "
        "of correctness, and predictions should be reviewed in context."
    )

# -------------------------------------------------
# FOOTER
# -------------------------------------------------
st.markdown("---")
st.caption("EDUPULSE AI  •  Student Feedback Intelligence  •  Built with Python, NLP and Machine Learning")
