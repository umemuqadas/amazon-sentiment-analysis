# Amazon Product Review Sentiment Analysis

A complete NLP project that analyzes the sentiment (Positive/Negative) of Amazon product reviews using TF-IDF and machine learning, with a single-page Streamlit frontend.

## Project Objectives
- Load and inspect the Amazon Product Reviews dataset.
- Clean review text (lowercase, remove HTML/URLs/special characters, remove stopwords while preserving negation words).
- Generate positive and negative word clouds.
- Vectorize text with TF-IDF.
- Train and evaluate Logistic Regression and Multinomial Naive Bayes.
- Select the best model and persist it (with the vectorizer) using Joblib.
- Provide a single-page Streamlit app for real sentiment prediction with confidence and history.

## Dataset
- Source: https://www.kaggle.com/datasets/dhruvlotia/amazon-review-sentiment-analysis
- File: `data/amazon_reviews.csv`
- Review text column: `verified_reviews`
- Sentiment label column: `feedback` (1 = Positive, 0 = Negative)

## NLP Preprocessing
- Lowercase conversion
- Remove HTML tags and URLs
- Remove unnecessary special characters
- Remove extra whitespace
- Remove stopwords while preserving negation words (not, no, never, ...)

## TF-IDF
TF-IDF (Term Frequency–Inverse Document Frequency) converts text into numerical features. TF measures how often a term appears in a document, while IDF measures how rare the term is across the corpus. Their product emphasizes sentiment-indicative words and downweights common filler words.

## Models Trained
- Logistic Regression (class_weight='balanced')
- Multinomial Naive Bayes

## Evaluation Results (test set, 20% held out, stratified)

| Model | Accuracy | Precision | Recall | F1-Score | Macro F1 |
|---|---|---|---|---|---|
| Logistic Regression | 0.9022 | 0.9495 | 0.9427 | 0.9461 | 0.7083 |
| Multinomial Naive Bayes | 0.9109 | 0.9109 | 1.0000 | 0.9534 | 0.4767 |

Selected model: **Logistic Regression** (best Macro F1-Score; actually detects negative reviews, unlike Naive Bayes which predicted all-positive).

## Project Structure
```
amazon-sentiment-analysis/
├── app.py
├── notebooks/week5_nlp.ipynb
├── data/amazon_reviews.csv
├── models/sentiment_model.joblib
├── models/tfidf_vectorizer.joblib
├── outputs/ (word clouds, confusion matrices, comparison chart)
├── src/preprocessing.py
├── README.md
├── requirements.txt
└── .gitignore
```

## Installation
```bash
pip install -r requirements.txt
```
For the notebook (word clouds, charts, Jupyter), use:
```bash
pip install -r requirements-notebook.txt
```

## Run the Streamlit App
```bash
streamlit run app.py
```
Then open http://localhost:8501

## Deploy on Streamlit Community Cloud
1. Push this folder to a GitHub repository (the `models/*.joblib` files must be committed — the app loads them at runtime):
   ```bash
   git init
   git add .
   git commit -m "Amazon sentiment analysis app"
   git remote add origin https://github.com/<your-username>/<repo-name>.git
   git push -u origin main
   ```
2. Go to https://share.streamlit.io → **Create app** → **Deploy a public app from GitHub**.
3. Select the repository, set **Main file path** to `app.py`, and click **Deploy**.
4. Streamlit installs `requirements.txt` and starts the app; the live URL looks like `https://<repo-name>-<username>.streamlit.app`.

Notes:
- `requirements.txt` contains only the runtime dependencies so cloud builds stay fast.
- The trained model (`models/sentiment_model.joblib`) and vectorizer (`models/tfidf_vectorizer.joblib`) are required in the repo — do not gitignore them.

## Run the Notebook
Open `notebooks/week5_nlp.ipynb` in Jupyter and run all cells.
