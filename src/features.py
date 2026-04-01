"""
Feature engineering module: Text preprocessing and feature extraction.

Handles tokenization, stopword removal, lemmatization, and construction
of document-term matrices for topic modeling.
"""

import re
import warnings

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

warnings.filterwarnings("ignore", category=FutureWarning)

# Aviation-specific stopwords to remove (too common in this domain to be informative)
AVIATION_STOPWORDS = {
    "flight", "airline", "plane", "airport", "passenger", "travel",
    "flew", "flying", "fly", "trip", "air", "seat", "board", "boarding",
}


def _load_spacy_model():
    """Load spaCy model, downloading if necessary."""
    import spacy
    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        from spacy.cli import download
        download("en_core_web_sm")
        return spacy.load("en_core_web_sm")


def clean_text(text: str) -> str:
    """Basic text cleaning: lowercase, remove special chars, normalize whitespace."""
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def lemmatize_texts(texts: list[str], batch_size: int = 500) -> list[str]:
    """
    Lemmatize a list of texts using spaCy.

    Parameters
    ----------
    texts : list[str]
        Raw or cleaned texts.
    batch_size : int
        spaCy pipe batch size.

    Returns
    -------
    list[str]
        Lemmatized texts with stopwords removed.
    """
    nlp = _load_spacy_model()
    nlp.max_length = 2_000_000

    lemmatized = []
    for doc in nlp.pipe(texts, batch_size=batch_size, disable=["ner", "parser"]):
        tokens = [
            token.lemma_
            for token in doc
            if (
                not token.is_stop
                and not token.is_punct
                and not token.is_space
                and len(token.lemma_) > 2
                and token.lemma_ not in AVIATION_STOPWORDS
            )
        ]
        lemmatized.append(" ".join(tokens))
    return lemmatized


def preprocess_reviews(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full preprocessing pipeline for review texts.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain 'review_text' column.

    Returns
    -------
    pd.DataFrame
        Original dataframe with added 'clean_text' and 'lemmatized_text' columns.
    """
    df = df.copy()
    print("Cleaning text...")
    df["clean_text"] = df["review_text"].apply(clean_text)

    print("Lemmatizing texts...")
    df["lemmatized_text"] = lemmatize_texts(df["clean_text"].tolist())

    # Remove empty documents
    df["doc_length"] = df["lemmatized_text"].str.split().str.len()
    empty_count = (df["doc_length"] < 3).sum()
    if empty_count > 0:
        print(f"Removing {empty_count} documents with fewer than 3 tokens.")
        df = df[df["doc_length"] >= 3].reset_index(drop=True)

    return df


def build_count_matrix(
    texts: list[str],
    max_features: int = 5000,
    min_df: int = 5,
    max_df: float = 0.85,
    ngram_range: tuple = (1, 2),
) -> tuple[np.ndarray, CountVectorizer]:
    """
    Build a count (bag-of-words) matrix for LDA.

    Returns
    -------
    tuple
        (document-term matrix, fitted vectorizer)
    """
    vectorizer = CountVectorizer(
        max_features=max_features,
        min_df=min_df,
        max_df=max_df,
        ngram_range=ngram_range,
    )
    dtm = vectorizer.fit_transform(texts)
    print(f"Count matrix: {dtm.shape[0]} docs x {dtm.shape[1]} terms")
    return dtm, vectorizer


def build_tfidf_matrix(
    texts: list[str],
    max_features: int = 5000,
    min_df: int = 5,
    max_df: float = 0.85,
    ngram_range: tuple = (1, 2),
) -> tuple[np.ndarray, TfidfVectorizer]:
    """
    Build a TF-IDF matrix for general analysis.

    Returns
    -------
    tuple
        (tfidf matrix, fitted vectorizer)
    """
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        min_df=min_df,
        max_df=max_df,
        ngram_range=ngram_range,
    )
    tfidf = vectorizer.fit_transform(texts)
    print(f"TF-IDF matrix: {tfidf.shape[0]} docs x {tfidf.shape[1]} terms")
    return tfidf, vectorizer


def compute_sentiment_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add TextBlob-based sentiment polarity and subjectivity scores.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain 'review_text' column.

    Returns
    -------
    pd.DataFrame
        With added 'polarity' and 'subjectivity' columns.
    """
    from textblob import TextBlob

    df = df.copy()
    print("Computing sentiment features...")
    sentiments = df["review_text"].apply(lambda x: TextBlob(x).sentiment)
    df["polarity"] = sentiments.apply(lambda s: round(s.polarity, 4))
    df["subjectivity"] = sentiments.apply(lambda s: round(s.subjectivity, 4))
    return df


def save_processed_data(df: pd.DataFrame, path: str = "data/processed/reviews_processed.csv") -> None:
    """Save processed dataframe."""
    from pathlib import Path as P
    P(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Saved processed data ({len(df)} rows) to {path}")
