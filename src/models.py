"""
Models module: LDA and BERTopic topic modeling implementations.

Provides functions to train, evaluate, and extract topics from airline reviews
using both classical (LDA) and neural (BERTopic) approaches.
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation

warnings.filterwarnings("ignore", category=FutureWarning)


# ─────────────────────────────────────────────
# LDA
# ─────────────────────────────────────────────

def train_lda(
    dtm,
    n_topics: int = 6,
    max_iter: int = 30,
    random_state: int = 42,
    learning_method: str = "online",
) -> LatentDirichletAllocation:
    """
    Train an LDA model on a document-term matrix.

    Parameters
    ----------
    dtm : sparse matrix
        Document-term count matrix from CountVectorizer.
    n_topics : int
        Number of topics to extract.
    max_iter : int
        Maximum number of EM iterations.
    random_state : int
        Seed for reproducibility.

    Returns
    -------
    LatentDirichletAllocation
        Fitted LDA model.
    """
    lda = LatentDirichletAllocation(
        n_components=n_topics,
        max_iter=max_iter,
        random_state=random_state,
        learning_method=learning_method,
        n_jobs=-1,
    )
    lda.fit(dtm)
    print(f"LDA trained: {n_topics} topics, perplexity={lda.perplexity(dtm):.2f}, "
          f"log-likelihood={lda.score(dtm):.2f}")
    return lda


def get_lda_topics(
    lda_model: LatentDirichletAllocation,
    vectorizer,
    n_words: int = 15,
) -> dict[int, list[str]]:
    """
    Extract top words per LDA topic.

    Returns
    -------
    dict
        {topic_id: [word1, word2, ...]}
    """
    feature_names = vectorizer.get_feature_names_out()
    topics = {}
    for idx, topic_dist in enumerate(lda_model.components_):
        top_indices = topic_dist.argsort()[-n_words:][::-1]
        topics[idx] = [feature_names[i] for i in top_indices]
    return topics


def get_lda_document_topics(
    lda_model: LatentDirichletAllocation,
    dtm,
) -> pd.DataFrame:
    """
    Get topic distributions for each document.

    Returns
    -------
    pd.DataFrame
        Columns: topic_0, topic_1, ..., dominant_topic
    """
    doc_topics = lda_model.transform(dtm)
    cols = [f"lda_topic_{i}" for i in range(doc_topics.shape[1])]
    df_topics = pd.DataFrame(doc_topics, columns=cols)
    df_topics["lda_dominant_topic"] = doc_topics.argmax(axis=1)
    df_topics["lda_topic_confidence"] = doc_topics.max(axis=1)
    return df_topics


def evaluate_lda_coherence(
    texts: list[str],
    dtm,
    vectorizer,
    topic_range: range = range(3, 12),
) -> list[dict]:
    """
    Evaluate LDA models across different topic counts using perplexity.

    Returns
    -------
    list[dict]
        [{n_topics, perplexity, log_likelihood}, ...]
    """
    results = []
    for n in topic_range:
        model = train_lda(dtm, n_topics=n)
        results.append({
            "n_topics": n,
            "perplexity": model.perplexity(dtm),
            "log_likelihood": model.score(dtm),
        })
    return results


# ─────────────────────────────────────────────
# BERTopic
# ─────────────────────────────────────────────

def train_bertopic(
    texts: list[str],
    min_topic_size: int = 30,
    n_gram_range: tuple = (1, 2),
    nr_topics: str | int = "auto",
    random_state: int = 42,
):
    """
    Train a BERTopic model on review texts.

    Parameters
    ----------
    texts : list[str]
        Preprocessed review texts.
    min_topic_size : int
        Minimum cluster size for HDBSCAN.
    n_gram_range : tuple
        N-gram range for c-TF-IDF representation.
    nr_topics : str or int
        Number of topics or "auto" for automatic reduction.

    Returns
    -------
    tuple
        (BERTopic model, topics list, probabilities array)
    """
    from bertopic import BERTopic
    from hdbscan import HDBSCAN
    from sentence_transformers import SentenceTransformer
    from umap import UMAP

    # Sub-models
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    umap_model = UMAP(
        n_neighbors=15,
        n_components=5,
        min_dist=0.0,
        metric="cosine",
        random_state=random_state,
    )
    hdbscan_model = HDBSCAN(
        min_cluster_size=min_topic_size,
        min_samples=10,
        metric="euclidean",
        prediction_data=True,
    )

    topic_model = BERTopic(
        embedding_model=embedding_model,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        n_gram_range=n_gram_range,
        nr_topics=nr_topics,
        verbose=True,
    )

    topics, probs = topic_model.fit_transform(texts)
    info = topic_model.get_topic_info()
    n_found = len(info[info["Topic"] != -1])
    n_outliers = (np.array(topics) == -1).sum()
    print(f"BERTopic: {n_found} topics found, {n_outliers} outlier documents")

    return topic_model, topics, probs


def get_bertopic_document_topics(
    topics: list[int],
    probs: np.ndarray,
) -> pd.DataFrame:
    """
    Build a DataFrame of BERTopic assignments per document.

    Returns
    -------
    pd.DataFrame
        Columns: bert_topic, bert_topic_prob
    """
    df = pd.DataFrame({
        "bert_topic": topics,
        "bert_topic_prob": probs if probs is not None else np.nan,
    })
    return df


def compare_topic_models(
    df: pd.DataFrame,
    lda_col: str = "lda_dominant_topic",
    bert_col: str = "bert_topic",
) -> pd.DataFrame:
    """
    Cross-tabulate LDA and BERTopic assignments to compare alignment.

    Returns
    -------
    pd.DataFrame
        Cross-tabulation matrix.
    """
    return pd.crosstab(
        df[lda_col], df[bert_col],
        margins=True, margins_name="Total",
    )
