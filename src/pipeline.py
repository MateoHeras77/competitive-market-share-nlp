"""
Pipeline module: End-to-end orchestration of the NLP competitive analysis.

Run with: uv run python -m src.pipeline
"""

import warnings
from pathlib import Path

import pandas as pd

from src.etl import generate_market_share, generate_reviews, save_raw_data, load_raw_data
from src.features import (
    build_count_matrix,
    compute_sentiment_features,
    preprocess_reviews,
    save_processed_data,
)
from src.models import (
    get_lda_document_topics,
    get_lda_topics,
    train_bertopic,
    train_lda,
    get_bertopic_document_topics,
)

warnings.filterwarnings("ignore")


def run_etl(n_reviews: int = 5000, force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Step 1: Generate or load raw data."""
    raw_path = Path("data/raw/reviews.csv")
    if raw_path.exists() and not force:
        print("Loading existing raw data...")
        return load_raw_data()

    print(f"Generating {n_reviews} synthetic reviews...")
    reviews = generate_reviews(n_reviews)
    market = generate_market_share()
    save_raw_data(reviews, market)
    return reviews, market


def run_preprocessing(reviews: pd.DataFrame) -> pd.DataFrame:
    """Step 2: Preprocess and feature-engineer."""
    processed_path = Path("data/processed/reviews_processed.csv")
    if processed_path.exists():
        print("Loading existing processed data...")
        df = pd.read_csv(processed_path, parse_dates=["review_date"])
        if "lemmatized_text" in df.columns:
            return df

    df = preprocess_reviews(reviews)
    df = compute_sentiment_features(df)
    save_processed_data(df)
    return df


def run_lda(df: pd.DataFrame, n_topics: int = 6) -> tuple[pd.DataFrame, dict]:
    """Step 3: Train LDA model."""
    print(f"\n{'='*60}")
    print(f"Training LDA with {n_topics} topics...")
    print(f"{'='*60}")

    dtm, vectorizer = build_count_matrix(df["lemmatized_text"].tolist())
    lda_model = train_lda(dtm, n_topics=n_topics)
    topics = get_lda_topics(lda_model, vectorizer)

    # Print topics
    for tid, words in topics.items():
        print(f"  Topic {tid}: {', '.join(words[:8])}")

    doc_topics = get_lda_document_topics(lda_model, dtm)
    df = pd.concat([df.reset_index(drop=True), doc_topics], axis=1)

    return df, topics


def run_bertopic(df: pd.DataFrame) -> pd.DataFrame:
    """Step 4: Train BERTopic model."""
    print(f"\n{'='*60}")
    print("Training BERTopic...")
    print(f"{'='*60}")

    topic_model, topics, probs = train_bertopic(df["lemmatized_text"].tolist())
    doc_topics = get_bertopic_document_topics(topics, probs)
    df = pd.concat([df.reset_index(drop=True), doc_topics], axis=1)

    # Print top BERTopic topics
    info = topic_model.get_topic_info()
    print("\nBERTopic Top Topics:")
    for _, row in info.head(10).iterrows():
        print(f"  Topic {row['Topic']}: {row['Name']} (n={row['Count']})")

    return df


def run_pipeline(
    n_reviews: int = 5000,
    n_lda_topics: int = 6,
    skip_bertopic: bool = False,
    force_regenerate: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Execute the full analysis pipeline.

    Parameters
    ----------
    n_reviews : int
        Number of synthetic reviews to generate.
    n_lda_topics : int
        Number of LDA topics.
    skip_bertopic : bool
        If True, skip the BERTopic step (faster for testing).
    force_regenerate : bool
        If True, regenerate data even if files exist.

    Returns
    -------
    tuple
        (processed reviews DataFrame, market share DataFrame)
    """
    print("=" * 60)
    print("COMPETITIVE MARKET SHARE NLP PIPELINE")
    print("=" * 60)

    # ETL
    reviews, market = run_etl(n_reviews, force=force_regenerate)
    print(f"\nReviews: {len(reviews):,} | Market records: {len(market)}")

    # Preprocessing
    df = run_preprocessing(reviews)
    print(f"Processed: {len(df):,} reviews after filtering")

    # LDA
    df, lda_topics = run_lda(df, n_topics=n_lda_topics)

    # BERTopic (optional)
    if not skip_bertopic:
        try:
            df = run_bertopic(df)
        except Exception as e:
            print(f"\nBERTopic failed (this is OK for quick runs): {e}")
            print("Continuing with LDA results only.")

    # Save final dataset
    save_path = "data/processed/reviews_final.csv"
    df.to_csv(save_path, index=False)
    print(f"\nFinal dataset saved to {save_path}")
    print(f"Columns: {list(df.columns)}")
    print("\nPipeline complete.")

    return df, market


if __name__ == "__main__":
    run_pipeline(n_reviews=5000, skip_bertopic=False)
