# 📧 Smart Email Spam & Emotion Classifier

A machine learning web app that detects spam emails and classifies non-spam emails by emotional tone (urgent, angry, happy, fear, sad, neutral).

**Live Demo:** *(add your Streamlit Cloud URL here after deploying)*

---

## Features

- **Spam Detection** — TF-IDF + Naive Bayes with adjustable confidence threshold
- **Emotion Classification** — Keyword matching + TextBlob sentiment analysis
- **Model Performance Tab** — Confusion matrix, AUC-ROC, top spam words
- **Dataset Insights Tab** — Class distribution, email length, emotion breakdown
- **Upload your own CSV** — Works with any dataset that has Subject, Body, Spam Label columns

## Tech Stack

| Library | Purpose |
|---------|---------|
| Streamlit | Web app framework |
| scikit-learn | TF-IDF vectorizer + Naive Bayes classifier |
| TextBlob | Sentiment polarity & subjectivity |
| pandas / numpy | Data handling |
| matplotlib / seaborn | Visualizations |

## Project Structure

```
spam_classifier/
├── app.py                    # Main Streamlit application
├── spam_email_dataset.csv    # Dataset (Subject, Body, Spam Label)
├── requirements.txt          # Python dependencies
└── README.md
```

## Dataset Format

Your CSV must have these columns:

| Column | Description |
|--------|-------------|
| `Subject` | Email subject line |
| `Body` | Email body text |
| `Spam Label` | 0 = Ham (not spam), 1 = Spam |

## Run Locally

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/spam-email-classifier.git
cd spam-email-classifier

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download TextBlob corpora
python -m textblob.download_corpora

# 4. Run the app
streamlit run app.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser.

## Deploy to Streamlit Cloud

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click **New app** → select your repo → set `app.py` as the main file
4. Click **Deploy** — done!

## How It Works

```
Email (Subject + Body)
        │
        ▼
  Preprocessing
  (lowercase, remove URLs, special chars)
        │
        ▼
   TF-IDF Vectorizer
   (5000 features, unigrams + bigrams)
        │
        ▼
   Naive Bayes Classifier
        │
   ┌────┴────┐
   │         │
 SPAM      NOT SPAM
   │         │
   ▼         ▼
  Flag    Emotion Classifier
          (keyword + TextBlob)
               │
          urgent / angry /
          happy / fear /
          sad / neutral
```

## Results

| Metric | Score |
|--------|-------|
| Accuracy | ~100% |
| AUC-ROC | ~1.0 |
| Precision (Spam) | ~100% |
| Recall (Spam) | ~100% |

## License

MIT
