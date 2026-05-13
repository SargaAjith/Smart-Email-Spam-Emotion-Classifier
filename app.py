import streamlit as st
import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from textblob import TextBlob

# ── Page config ────────────────────────────────────────────
st.set_page_config(
    page_title="Email Spam & Emotion Classifier",
    page_icon="📧",
    layout="wide"
)

# ── Custom CSS — Bold light theme, all colors hardcoded ────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');

  /* ── Base ── */
  html, body,
  [data-testid="stAppViewContainer"],
  [data-testid="stMain"], .main, .block-container {
      font-family: 'Inter', sans-serif !important;
      background-color: #F0F4FF !important;
      color: #111827 !important;
      font-size: 16px !important;
  }

  /* ── General text bump ── */
  p, li, div, td, th {
      font-size: 1rem !important;
  }

  /* ── Sidebar ── */
  [data-testid="stSidebar"] {
      background: linear-gradient(160deg, #1e3a5f 0%, #162d4a 100%) !important;
      border-right: none !important;
  }
  [data-testid="stSidebar"] * {
      color: #E8F0FE !important;
      font-family: 'Inter', sans-serif !important;
  }
  [data-testid="stSidebar"] h1,
  [data-testid="stSidebar"] h2,
  [data-testid="stSidebar"] h3 {
      color: #ffffff !important;
      font-weight: 700 !important;
  }
  [data-testid="stSidebar"] hr {
      border-color: rgba(255,255,255,0.15) !important;
  }
  [data-testid="stSidebar"] .stSlider label { color: #c8d8f0 !important; }
  [data-testid="stSidebar"] .stSlider [data-testid="stTickBar"] { color: #a0b8d8 !important; }

  /* ── File uploader in sidebar ── */
  [data-testid="stSidebar"] [data-testid="stFileUploader"] {
      background: rgba(255,255,255,0.08) !important;
      border: 2px dashed rgba(255,255,255,0.45) !important;
      border-radius: 12px !important;
      padding: 4px !important;
  }
  [data-testid="stSidebar"] [data-testid="stFileUploader"] * {
      color: #E8F0FE !important;
  }
  [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
      background: rgba(255,255,255,0.06) !important;
      border: 2px dashed rgba(255,255,255,0.4) !important;
      border-radius: 10px !important;
  }
  [data-testid="stSidebar"] [data-testid="stFileUploaderDropzoneInstructions"] {
      color: #c8d8f0 !important;
  }
  [data-testid="stSidebar"] [data-testid="stFileUploaderDropzoneInstructions"] span,
  [data-testid="stSidebar"] [data-testid="stFileUploaderDropzoneInstructions"] small,
  [data-testid="stSidebar"] [data-testid="stFileUploaderDropzoneInstructions"] p {
      color: #c8d8f0 !important;
  }
  /* Browse files button */
  [data-testid="stSidebar"] [data-testid="stFileUploader"] button,
  [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button {
      background: rgba(255,255,255,0.15) !important;
      color: #ffffff !important;
      border: 1.5px solid rgba(255,255,255,0.4) !important;
      border-radius: 8px !important;
      font-weight: 600 !important;
  }
  [data-testid="stSidebar"] [data-testid="stFileUploader"] button:hover,
  [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button:hover {
      background: rgba(255,255,255,0.28) !important;
      border-color: #ffffff !important;
  }
  /* Upload label */
  [data-testid="stSidebar"] .stFileUploader label {
      color: #ffffff !important;
      font-weight: 700 !important;
      font-size: 0.88rem !important;
  }
  /* File size / type hint text */
  [data-testid="stSidebar"] .stFileUploader .uploadedFileData,
  [data-testid="stSidebar"] .stFileUploader [data-testid="stMarkdownContainer"] p {
      color: #a0c0e8 !important;
      font-size: 0.8rem !important;
  }

  /* ── All headings ── */
  h1, h2, h3, h4, h5, h6 {
      color: #111827 !important;
      font-family: 'Inter', sans-serif !important;
      font-weight: 700 !important;
  }

  /* ── Tabs ── */
  .stTabs [data-baseweb="tab-list"] {
      background: #ffffff !important;
      border-radius: 12px !important;
      padding: 4px !important;
      gap: 4px !important;
      box-shadow: 0 1px 4px rgba(0,0,0,0.08) !important;
  }
  .stTabs [data-baseweb="tab"] {
      color: #374151 !important;
      font-weight: 600 !important;
      font-size: 1.05rem !important;
      border-radius: 8px !important;
      padding: 10px 24px !important;
  }
  .stTabs [aria-selected="true"] {
      background: #1e3a5f !important;
      color: #ffffff !important;
      border-radius: 8px !important;
  }

  /* ── Inputs ── */
  .stTextInput input, .stTextArea textarea {
      background: #ffffff !important;
      color: #111827 !important;
      border: 2px solid #CBD5E1 !important;
      border-radius: 10px !important;
      font-size: 1.05rem !important;
      font-family: 'Inter', sans-serif !important;
  }
  .stTextInput input:focus, .stTextArea textarea:focus {
      border-color: #1e3a5f !important;
      box-shadow: 0 0 0 3px rgba(30,58,95,0.12) !important;
  }
  .stTextInput label, .stTextArea label {
      color: #1e3a5f !important;
      font-weight: 700 !important;
      font-size: 1rem !important;
      text-transform: uppercase !important;
      letter-spacing: 0.04em !important;
  }

  /* ── Primary button ── */
  .stButton > button[kind="primary"] {
      background: linear-gradient(135deg, #1e3a5f 0%, #2563EB 100%) !important;
      color: #ffffff !important;
      font-size: 1.05rem !important;
      font-weight: 700 !important;
      border: none !important;
      border-radius: 12px !important;
      padding: 0.7rem 2rem !important;
      letter-spacing: 0.02em !important;
      box-shadow: 0 4px 14px rgba(30,58,95,0.35) !important;
      transition: all 0.2s !important;
  }
  .stButton > button[kind="primary"]:hover {
      transform: translateY(-1px) !important;
      box-shadow: 0 6px 20px rgba(30,58,95,0.45) !important;
  }

  /* ── Secondary buttons ── */
  .stButton > button {
      background: #ffffff !important;
      color: #1e3a5f !important;
      border: 2px solid #CBD5E1 !important;
      border-radius: 10px !important;
      font-weight: 600 !important;
      font-size: 1rem !important;
      transition: all 0.15s !important;
  }
  .stButton > button:hover {
      border-color: #1e3a5f !important;
      background: #EFF6FF !important;
      color: #1e3a5f !important;
  }

  /* ── Metrics ── */
  [data-testid="stMetric"] {
      background: #ffffff !important;
      border-radius: 14px !important;
      padding: 1.2rem 1.4rem !important;
      border: 1.5px solid #E2E8F0 !important;
      box-shadow: 0 2px 10px rgba(0,0,0,0.06) !important;
  }
  [data-testid="stMetricLabel"] p {
      color: #64748B !important;
      font-size: 0.82rem !important;
      font-weight: 600 !important;
      text-transform: uppercase !important;
      letter-spacing: 0.05em !important;
  }
  [data-testid="stMetricValue"] {
      color: #111827 !important;
      font-size: 1.8rem !important;
      font-weight: 800 !important;
  }

  /* ── Dataframe ── */
  [data-testid="stDataFrame"] {
      border-radius: 12px !important;
      overflow: hidden !important;
      border: 1.5px solid #E2E8F0 !important;
  }

  /* ── Page title ── */
  .page-title {
      font-size: 2.1rem !important;
      font-weight: 800 !important;
      color: #111827 !important;
      letter-spacing: -0.02em !important;
      margin-bottom: 4px !important;
  }
  .page-subtitle {
      font-size: 1rem !important;
      color: #6B7280 !important;
      font-weight: 400 !important;
      margin-bottom: 1.5rem !important;
  }

  /* ── Result cards ── */
  .rcard {
      border-radius: 14px;
      padding: 1.4rem 1.6rem;
      margin: 2px 0;
  }
  .rcard h3 {
      font-size: 1.3rem !important;
      font-weight: 800 !important;
      margin: 0 0 8px 0 !important;
  }
  .rcard p {
      font-size: 1rem !important;
      margin: 4px 0 !important;
      font-weight: 500 !important;
  }
  .rcard-spam     { background:#FEE2E2; border:2px solid #EF4444; color:#7F1D1D; }
  .rcard-ham      { background:#DCFCE7; border:2px solid #22C55E; color:#14532D; }
  .rcard-emotion  { background:#EEF2FF; border:2px solid #6366F1; color:#1E1B4B; }
  .rcard-sentiment{ background:#FDF4FF; border:2px solid #A855F7; color:#3B0764; }
  .rcard-na       { background:#FFF7ED; border:2px solid #F97316; color:#7C2D12; }

  /* ── Section label ── */
  .section-label {
      font-size: 0.88rem !important;
      font-weight: 700 !important;
      color: #1e3a5f !important;
      text-transform: uppercase !important;
      letter-spacing: 0.08em !important;
      margin: 1.6rem 0 0.5rem 0 !important;
      display: block !important;
  }

  /* ── How-it-works box ── */
  .how-box {
      background: #ffffff;
      border-radius: 14px;
      padding: 1.2rem 1.4rem;
      border: 1.5px solid #E2E8F0;
      box-shadow: 0 2px 8px rgba(0,0,0,0.05);
      margin-top: 1.8rem;
  }
  .how-box strong { color: #111827 !important; font-weight: 700 !important; font-size: 1.05rem !important; }
  .how-box ol { color: #374151 !important; font-size: 0.97rem !important;
                padding-left: 1.1rem !important; margin-top: 0.6rem !important; }
  .how-box li { margin-bottom: 0.45rem !important; }
  .how-box b  { color: #1e3a5f !important; }

  /* ── Demo cards (replaces quick examples) ── */
  .demo-card {
      background: #ffffff;
      border-radius: 14px;
      padding: 1rem 1.2rem;
      border: 1.5px solid #E2E8F0;
      box-shadow: 0 2px 8px rgba(0,0,0,0.05);
      cursor: pointer;
      transition: all 0.15s;
  }
  .demo-card:hover { border-color: #1e3a5f; box-shadow: 0 4px 16px rgba(30,58,95,0.15); }
  .demo-card .dc-badge {
      display: inline-block;
      font-size: 0.78rem;
      font-weight: 700;
      padding: 3px 10px;
      border-radius: 20px;
      margin-bottom: 8px;
      text-transform: uppercase;
      letter-spacing: 0.05em;
  }
  .demo-card .dc-subject {
      font-size: 0.97rem;
      font-weight: 700;
      color: #111827;
      margin: 0 0 4px 0;
  }
  .demo-card .dc-body {
      font-size: 0.88rem;
      color: #6B7280;
      margin: 0;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
  }
</style>
""", unsafe_allow_html=True)

# ── Constants ──────────────────────────────────────────────
EMOTION_KEYWORDS = {
    "urgent": ["urgent", "urgently", "asap", "immediately", "critical",
               "deadline", "right away", "as soon as possible", "emergency", "time-sensitive"],
    "angry":  ["angry", "furious", "unacceptable", "worst", "terrible",
               "hate", "disgusted", "outraged", "infuriated", "ridiculous", "appalling"],
    "happy":  ["great", "wonderful", "excited", "love", "fantastic",
               "amazing", "happy", "thrilled", "delighted", "awesome", "excellent"],
    "fear":   ["afraid", "worried", "scared", "risk", "danger",
               "threat", "concerned", "anxious", "nervous", "alarming"],
    "sad":    ["sad", "sorry", "unfortunately", "regret", "disappoint",
               "miss", "upset", "bad news", "apologize", "condolences"],
}

EMOTION_EMOJI = {
    "urgent": "⚡", "angry": "😠", "happy": "😊",
    "fear": "😨", "sad": "😢", "neutral": "😐"
}

EMOTION_COLOR = {
    "urgent": "#f59e0b", "angry": "#ef4444", "happy": "#22c55e",
    "fear":   "#8b5cf6", "sad":   "#3b82f6", "neutral": "#6b7280"
}

# ── Helper functions ───────────────────────────────────────
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = re.sub(r"\[.*?\]", "", text)
    text = re.sub(r"\b\d+\b", "NUM", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def classify_emotion(text):
    t = text.lower()
    for emotion, keywords in EMOTION_KEYWORDS.items():
        if any(kw in t for kw in keywords):
            return emotion
    polarity = TextBlob(text).sentiment.polarity
    if polarity > 0.3:  return "happy"
    if polarity < -0.3: return "angry"
    return "neutral"

def get_textblob_sentiment(text):
    blob = TextBlob(text)
    return round(blob.sentiment.polarity, 3), round(blob.sentiment.subjectivity, 3)

# ── Model training (cached) ────────────────────────────────
@st.cache_resource
def train_model(df):
    df = df.copy()
    df["text"]       = df["Subject"].fillna("") + " " + df["Body"].fillna("")
    df["clean_text"] = df["text"].apply(preprocess_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"], df["Spam Label"],
        test_size=0.2, random_state=42, stratify=df["Spam Label"]
    )

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", max_features=5000, ngram_range=(1, 2))),
        ("clf",   MultinomialNB(alpha=0.1))
    ])
    pipeline.fit(X_train, y_train)

    y_pred   = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    auc      = roc_auc_score(y_test, pipeline.predict_proba(X_test)[:, 1])
    report   = classification_report(y_test, y_pred, target_names=["Ham", "Spam"], output_dict=True)
    cm       = confusion_matrix(y_test, y_pred)

    return pipeline, accuracy, auc, report, cm, df

@st.cache_data
def load_default_data():
    return pd.read_csv("spam_email_dataset.csv", encoding="latin-1")

# ── Sidebar ────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/email.png", width=60)
    st.title("📧 Email Classifier")
    st.markdown("---")

    st.subheader("📂 Dataset")
    uploaded = st.file_uploader("Upload your CSV", type=["csv"])
    if uploaded:
        df_raw = pd.read_csv(uploaded, encoding="latin-1")
        st.success(f"Loaded {len(df_raw)} rows")
    else:
        try:
            df_raw = load_default_data()
            st.info(f"Using default dataset ({len(df_raw)} rows)")
        except FileNotFoundError:
            st.error("Upload a CSV with columns: Subject, Body, Spam Label")
            st.stop()

    st.markdown("---")
    st.subheader("⚙️ Settings")
    threshold = st.slider("Spam threshold", 0.1, 0.9, 0.5, 0.05,
                          help="Probability above this = spam")
    st.markdown("---")
    st.caption("Built with Streamlit · scikit-learn · TextBlob")

# ── Train model ────────────────────────────────────────────
with st.spinner("Training model on your dataset..."):
    pipeline, accuracy, auc, report, cm, df = train_model(df_raw)

# ── Main layout ────────────────────────────────────────────
st.markdown('<p class="page-title">📧 Smart Email Spam & Emotion Classifier</p>', unsafe_allow_html=True)
st.markdown('<p class="page-subtitle">Detects spam · classifies non-spam emails by emotional tone (Naive Bayes + TextBlob)</p>', unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["🔍 Classify Email", "📊 Model Performance", "📈 Dataset Insights"])

# ────────────────────────────────────────────────────────────
# TAB 1 – Classify
# ────────────────────────────────────────────────────────────
with tab1:
    st.markdown('<span class="section-label">✏️ Compose Email</span>', unsafe_allow_html=True)

    subject = st.text_input("Subject", placeholder="e.g. Meeting Agenda for Tomorrow",
                            key="subject_input")
    body    = st.text_area("Body", height=180, placeholder="Paste the email body here...",
                           key="body_input")

    st.markdown("")
    analyze_clicked = st.button("🔍 Analyze Email", type="primary", use_container_width=True)

    # ── Try These Examples section ──────────────────────────
    st.markdown('<span class="section-label">🎯 Try These Examples — Click to Instantly Analyze</span>',
                unsafe_allow_html=True)

    DEMO_EXAMPLES = [
        {
            "badge": "💰 Spam",
            "badge_bg": "#FEE2E2", "badge_color": "#991B1B",
            "subject": "Win $1,000,000 Now! Limited Time Offer!",
            "body": "Congratulations! You have been selected. Click here to claim your FREE prize immediately! Call 0800-XXX now. Limited time only!",
        },
        {
            "badge": "⚡ Urgent",
            "badge_bg": "#FEF9C3", "badge_color": "#92400E",
            "subject": "Project Deadline Reminder",
            "body": "Hi team, this is critical — I need the report submitted urgently by end of day today. Please treat this as an emergency.",
        },
        {
            "badge": "😠 Angry",
            "badge_bg": "#FFE4E6", "badge_color": "#9F1239",
            "subject": "Terrible Service Complaint",
            "body": "I am absolutely furious about this completely unacceptable and ridiculous situation. Your service has been the worst I have ever experienced.",
        },
        {
            "badge": "😊 Happy",
            "badge_bg": "#DCFCE7", "badge_color": "#166534",
            "subject": "Team Lunch on Friday!",
            "body": "Hi everyone! Just wanted to say the team lunch was absolutely amazing and wonderful. So thrilled and delighted to work with such an awesome group!",
        },
    ]

    demo_cols = st.columns(4)
    demo_clicked_idx = None
    for i, ex in enumerate(DEMO_EXAMPLES):
        with demo_cols[i]:
            st.markdown(f"""
<div class="demo-card">
  <span class="dc-badge" style="background:{ex['badge_bg']};color:{ex['badge_color']};">{ex['badge']}</span>
  <p class="dc-subject">{ex['subject']}</p>
  <p class="dc-body">{ex['body'][:60]}…</p>
</div>""", unsafe_allow_html=True)
            if st.button("▶ Run this", key=f"demo_{i}", use_container_width=True):
                demo_clicked_idx = i

    # Resolve input: demo click overrides manual input
    if demo_clicked_idx is not None:
        active_subject = DEMO_EXAMPLES[demo_clicked_idx]["subject"]
        active_body    = DEMO_EXAMPLES[demo_clicked_idx]["body"]
        run_analysis   = True
    elif analyze_clicked:
        active_subject = subject
        active_body    = body
        run_analysis   = bool(subject.strip() or body.strip())
    else:
        run_analysis   = False
        active_subject = subject
        active_body    = body

    if analyze_clicked and not (subject.strip() or body.strip()) and demo_clicked_idx is None:
        st.warning("Please enter a subject or body, or click a demo example above.")

    if run_analysis:
        full_text  = f"{active_subject} {active_body}"
        clean      = preprocess_text(full_text)
        spam_prob  = pipeline.predict_proba([clean])[0][1]
        is_spam    = spam_prob >= threshold
        polarity, subjectivity = get_textblob_sentiment(full_text)
        emotion    = classify_emotion(full_text) if not is_spam else None

        st.markdown('<span class="section-label">📋 Results</span>', unsafe_allow_html=True)

        # Show which email was analyzed
        st.markdown(f"""
<div style="background:#f8faff;border:1.5px solid #CBD5E1;border-radius:10px;
            padding:0.9rem 1.2rem;margin-bottom:1rem;">
  <span style="font-size:0.82rem;font-weight:700;color:#6B7280;text-transform:uppercase;
               letter-spacing:0.05em;">Analyzed Email</span>
  <p style="font-size:1rem;font-weight:700;color:#111827;margin:4px 0 2px 0;">📩 {active_subject}</p>
  <p style="font-size:0.92rem;color:#6B7280;margin:0;">{active_body[:120]}{'…' if len(active_body)>120 else ''}</p>
</div>""", unsafe_allow_html=True)

        r1, r2, r3 = st.columns(3)

        if is_spam:
            r1.markdown(f"""
<div class="rcard rcard-spam">
  <h3>🚫 SPAM DETECTED</h3>
  <p>Confidence: <strong>{round(spam_prob*100,1)}%</strong></p>
  <p style="opacity:0.8;font-size:0.9rem;">Above threshold ({int(threshold*100)}%)</p>
</div>""", unsafe_allow_html=True)
        else:
            r1.markdown(f"""
<div class="rcard rcard-ham">
  <h3>✅ NOT SPAM</h3>
  <p>Spam prob: <strong>{round(spam_prob*100,1)}%</strong></p>
  <p style="opacity:0.8;font-size:0.9rem;">Below threshold ({int(threshold*100)}%)</p>
</div>""", unsafe_allow_html=True)

        if emotion:
            r2.markdown(f"""
<div class="rcard rcard-emotion">
  <h3>{EMOTION_EMOJI.get(emotion,'❓')} {emotion.upper()}</h3>
  <p>Emotional tone detected</p>
  <p style="opacity:0.8;font-size:0.9rem;">via keyword + sentiment</p>
</div>""", unsafe_allow_html=True)
        else:
            r2.markdown("""
<div class="rcard rcard-na">
  <h3>⛔ N/A</h3>
  <p>Emotion skipped for spam</p>
</div>""", unsafe_allow_html=True)

        pol_label = "Positive 😊" if polarity > 0.1 else ("Negative 😞" if polarity < -0.1 else "Neutral 😐")
        r3.markdown(f"""
<div class="rcard rcard-sentiment">
  <h3>📊 Sentiment</h3>
  <p>Polarity: <strong>{polarity}</strong> — {pol_label}</p>
  <p>Subjectivity: <strong>{subjectivity}</strong></p>
</div>""", unsafe_allow_html=True)

        st.markdown('<span class="section-label">📉 Spam Probability Gauge</span>', unsafe_allow_html=True)
        bar_color  = "#EF4444" if is_spam else "#22C55E"
        rest_color = "#FEE2E2" if is_spam else "#DCFCE7"
        fig, ax = plt.subplots(figsize=(9, 0.8))
        fig.patch.set_facecolor("#ffffff")
        ax.set_facecolor("#ffffff")
        ax.barh([""], [spam_prob],        color=bar_color,  height=0.55)
        ax.barh([""], [1 - spam_prob], left=[spam_prob], color=rest_color, height=0.55)
        ax.axvline(threshold, color="#374151", linestyle="--", linewidth=1.5,
                   label=f"Threshold ({threshold})")
        ax.set_xlim(0, 1)
        ax.set_xlabel("Spam probability", color="#374151", fontsize=11, fontweight="600")
        ax.tick_params(colors="#374151", labelsize=10)
        ax.legend(fontsize=10, loc="upper right", facecolor="#fff", edgecolor="#ddd")
        for sp in ax.spines.values(): sp.set_edgecolor("#E2E8F0")
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

# ────────────────────────────────────────────────────────────
# TAB 2 – Model Performance
# ────────────────────────────────────────────────────────────
with tab2:
    st.markdown('<span class="section-label">📐 Key Metrics</span>', unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy",         f"{round(accuracy * 100, 2)}%")
    m2.metric("AUC-ROC",          f"{round(auc, 4)}")
    m3.metric("Precision (Spam)", f"{round(report['Spam']['precision'] * 100, 1)}%")
    m4.metric("Recall (Spam)",    f"{round(report['Spam']['recall'] * 100, 1)}%")

    st.markdown("")
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown('<span class="section-label">🔲 Confusion Matrix</span>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(5, 4))
        fig.patch.set_facecolor("#ffffff")
        ax.set_facecolor("#ffffff")
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Ham", "Spam"],
                    yticklabels=["Ham", "Spam"], ax=ax,
                    annot_kws={"color": "#111827", "fontsize": 15, "fontweight": "bold"})
        ax.set_ylabel("Actual",    color="#111827", fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted", color="#111827", fontsize=11, fontweight="bold")
        ax.set_title("Confusion Matrix", color="#111827", fontsize=13, fontweight="bold")
        ax.tick_params(colors="#374151", labelsize=10)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col_b:
        st.markdown('<span class="section-label">🔤 Top Spam-Indicating Words</span>', unsafe_allow_html=True)
        tfidf_step     = pipeline.named_steps["tfidf"]
        nb_step        = pipeline.named_steps["clf"]
        feature_names  = tfidf_step.get_feature_names_out()
        spam_log_probs = nb_step.feature_log_prob_[1]
        top_idx        = spam_log_probs.argsort()[-15:]

        fig, ax = plt.subplots(figsize=(5, 4))
        fig.patch.set_facecolor("#ffffff")
        ax.set_facecolor("#ffffff")
        ax.barh([feature_names[i] for i in top_idx],
                spam_log_probs[top_idx], color="#EF4444", edgecolor="#B91C1C", linewidth=0.5)
        ax.set_xlabel("Log Probability", color="#374151", fontsize=10, fontweight="600")
        ax.set_title("Top 15 Spam Words", color="#111827", fontsize=13, fontweight="bold")
        ax.tick_params(colors="#374151", labelsize=9)
        for sp in ax.spines.values(): sp.set_edgecolor("#E2E8F0")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.markdown('<span class="section-label">📋 Full Classification Report</span>', unsafe_allow_html=True)
    report_df = pd.DataFrame(report).T.round(3)
    st.dataframe(report_df, use_container_width=True)

# ────────────────────────────────────────────────────────────
# TAB 3 – Dataset Insights
# ────────────────────────────────────────────────────────────
with tab3:
    st.markdown('<span class="section-label">📦 Dataset Overview</span>', unsafe_allow_html=True)

    df_view = df.copy()
    df_view["label"] = df_view["Spam Label"].map({0: "ham", 1: "spam"})

    ov1, ov2, ov3 = st.columns(3)
    ov1.metric("Total Emails", len(df_view))
    ov2.metric("Spam Emails",  int(df_view["Spam Label"].sum()))
    ov3.metric("Ham Emails",   int((df_view["Spam Label"] == 0).sum()))

    st.markdown("")
    c1, c2 = st.columns(2)

    with c1:
        st.markdown('<span class="section-label">📊 Class Distribution</span>', unsafe_allow_html=True)
        counts = df_view["label"].value_counts()
        fig, ax = plt.subplots(figsize=(4, 3.5))
        fig.patch.set_facecolor("#ffffff")
        ax.set_facecolor("#ffffff")
        bars = ax.bar(counts.index, counts.values,
                      color=["#3B82F6", "#EF4444"], edgecolor="#CBD5E1", linewidth=0.6, width=0.5)
        for bar, v in zip(bars, counts.values):
            ax.text(bar.get_x() + bar.get_width()/2, v + 8, str(v),
                    ha="center", fontweight="bold", color="#111827", fontsize=11)
        ax.set_ylabel("Count", color="#374151", fontweight="600")
        ax.set_title("Spam vs Ham", color="#111827", fontsize=12, fontweight="bold")
        ax.tick_params(colors="#374151", labelsize=10)
        for sp in ax.spines.values(): sp.set_edgecolor("#E2E8F0")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with c2:
        st.markdown('<span class="section-label">📏 Email Length Distribution</span>', unsafe_allow_html=True)
        df_view["text_length"] = df_view["text"].apply(len)
        fig, ax = plt.subplots(figsize=(4, 3.5))
        fig.patch.set_facecolor("#ffffff")
        ax.set_facecolor("#ffffff")
        for label, color in [("spam", "#EF4444"), ("ham", "#3B82F6")]:
            df_view[df_view["label"] == label]["text_length"].plot(
                kind="hist", bins=40, alpha=0.65, ax=ax, label=label, color=color)
        ax.set_xlabel("Characters", color="#374151", fontweight="600")
        ax.set_ylabel("Frequency",  color="#374151", fontweight="600")
        ax.set_title("Email Length by Label", color="#111827", fontsize=12, fontweight="bold")
        ax.tick_params(colors="#374151", labelsize=9)
        ax.legend(facecolor="#fff", edgecolor="#E2E8F0", fontsize=9)
        for sp in ax.spines.values(): sp.set_edgecolor("#E2E8F0")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.markdown('<span class="section-label">😊 Emotion Distribution (Ham Emails)</span>', unsafe_allow_html=True)
    ham_df = df_view[df_view["label"] == "ham"].copy()
    ham_df["emotion"] = ham_df["text"].apply(classify_emotion)
    emotion_counts = ham_df["emotion"].value_counts()
    palette = ["#3B82F6", "#EF4444", "#F59E0B", "#22C55E", "#8B5CF6", "#64748B"]

    ec1, ec2 = st.columns(2)
    with ec1:
        fig, ax = plt.subplots(figsize=(5, 3.5))
        fig.patch.set_facecolor("#ffffff")
        ax.set_facecolor("#ffffff")
        ax.bar(emotion_counts.index, emotion_counts.values,
               color=palette[:len(emotion_counts)], edgecolor="#CBD5E1", linewidth=0.5)
        ax.set_ylabel("Count", color="#374151", fontweight="600")
        ax.set_title("Emotion Breakdown", color="#111827", fontsize=12, fontweight="bold")
        ax.tick_params(axis="x", rotation=20, colors="#374151", labelsize=9)
        ax.tick_params(axis="y", colors="#374151", labelsize=9)
        for sp in ax.spines.values(): sp.set_edgecolor("#E2E8F0")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with ec2:
        fig, ax = plt.subplots(figsize=(5, 3.5))
        fig.patch.set_facecolor("#ffffff")
        wedges, texts, autotexts = ax.pie(
            emotion_counts.values, labels=emotion_counts.index,
            autopct="%1.1f%%", colors=palette[:len(emotion_counts)],
            startangle=140, pctdistance=0.82,
            wedgeprops=dict(edgecolor="white", linewidth=1.8)
        )
        for t in texts:     t.set_color("#111827"); t.set_fontsize(9); t.set_fontweight("600")
        for t in autotexts: t.set_color("#111827"); t.set_fontsize(8)
        ax.set_title("Emotion Share", color="#111827", fontsize=12, fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.markdown('<span class="section-label">📄 Sample Emails</span>', unsafe_allow_html=True)
    n = st.slider("Number of samples", 5, 30, 10)
    sample_df = df_view[["Subject", "Body", "label"]].sample(n, random_state=42)
    st.dataframe(sample_df, use_container_width=True)
