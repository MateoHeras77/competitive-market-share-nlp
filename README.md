# Competitive Market Share Analysis with NLP

Airline competitive positioning analysis on **YYZ (Toronto Pearson)** routes using topic modeling on simulated passenger reviews. Combines **LDA** and **BERTopic** to extract perception themes (service quality, punctuality, comfort) and correlates them with market share data for competitive intelligence.

## Project Structure

```
competitive-market-share-nlp/
├── src/
│   ├── __init__.py
│   ├── etl.py            # Synthetic data generation & loading
│   ├── features.py       # Text preprocessing & feature engineering
│   ├── models.py         # LDA & BERTopic topic modeling
│   ├── utils.py          # Visualization & helper utilities
│   └── pipeline.py       # End-to-end orchestration
├── notebooks/
│   ├── 01_eda.ipynb              # Exploratory data analysis
│   ├── 02_topic_modeling.ipynb   # LDA & BERTopic deep dive
│   └── 03_competitive_intel.ipynb # Market share & competitive analysis
├── data/
│   ├── raw/              # Generated synthetic datasets
│   └── processed/        # Cleaned & feature-engineered data
├── idea.md               # Project concept
├── pyproject.toml        # Dependencies & project metadata
└── README.md
```

## Quick Start

```bash
# Install dependencies
uv sync

# Run the full pipeline (generates data, preprocesses, models)
uv run python -m src.pipeline

# Launch notebooks
uv run jupyter notebook notebooks/
```

## Methodology

1. **Synthetic Data Generation**: 5,000+ passenger reviews with controlled topic/sentiment distributions across 6 airlines and 8 YYZ routes.
2. **Text Preprocessing**: Tokenization, stopword removal, lemmatization via spaCy.
3. **LDA Topic Modeling**: Interpretable Bayesian topic extraction with coherence optimization.
4. **BERTopic Neural Modeling**: Transformer-based embeddings + HDBSCAN clustering for granular topics.
5. **Competitive Intelligence**: Topic prevalence and sentiment by airline/route, correlated with market share.

## Key Airlines Analyzed

- Air Canada (AC)
- WestJet (WS)
- Porter Airlines (PD)
- United Airlines (UA)
- American Airlines (AA)
- Delta Air Lines (DL)

## Key Routes from YYZ

YYZ-YVR, YYZ-YUL, YYZ-YYC, YYZ-ORD, YYZ-JFK, YYZ-LAX, YYZ-LHR, YYZ-MIA

## Tech Stack

- **NLP**: spaCy, Gensim (LDA), BERTopic, sentence-transformers
- **ML**: scikit-learn, HDBSCAN, UMAP
- **Explainability**: SHAP
- **Visualization**: Plotly, matplotlib, seaborn, WordCloud, pyLDAvis
- **Data**: pandas, numpy, Faker
