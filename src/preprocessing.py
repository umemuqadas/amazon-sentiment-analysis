import re
import string

import nltk
from nltk.corpus import stopwords


def _ensure_stopwords():
    try:
        stopwords.words("english")
    except LookupError:
        nltk.download("stopwords", quiet=True)


_ensure_stopwords()

ENGLISH_STOPWORDS = set(stopwords.words("english"))

# Negation words that carry sentiment signal and must be preserved.
NEGATION_WORDS = {
    "no", "nor", "not", "don", "doesn", "didn", "hadn", "hasn", "haven",
    "isn", "aren", "wasn", "weren", "won", "wouldn", "shouldn", "couldn",
    "can", "cannot", "ain", "needn", "mightn", "mustn",
}

# Stopwords to remove, with negation words removed so they are kept.
STOPWORDS = ENGLISH_STOPWORDS - NEGATION_WORDS


def clean_text(text):
    """Clean a single review text string.

    Steps:
        1. Lowercase conversion.
        2. Remove HTML tags.
        3. Remove URLs.
        4. Remove unnecessary special characters (keep letters, digits,
           whitespace and apostrophes).
        5. Remove extra whitespace.
        6. Remove stopwords while preserving negation words.
    """
    if not isinstance(text, str):
        return ""

    # Lowercase.
    text = text.lower()

    # Remove HTML tags.
    text = re.sub(r"<[^>]+>", " ", text)

    # Remove URLs.
    text = re.sub(r"http\S+|www\.\S+", " ", text)

    # Remove email addresses.
    text = re.sub(r"\S+@\S+", " ", text)

    # Keep letters, digits, whitespace and apostrophes; drop everything else.
    text = re.sub(r"[^a-z0-9\s']", " ", text)

    # Collapse apostrophe-only tokens and standalone apostrophes.
    text = re.sub(r"\s+'\s+", " ", text)
    text = re.sub(r"'", "", text)

    # Remove extra whitespace.
    text = re.sub(r"\s+", " ", text).strip()

    # Remove stopwords while preserving negation words.
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOPWORDS]
    text = " ".join(tokens)

    return text

