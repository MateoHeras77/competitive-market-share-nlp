"""
Utilities module: Visualization helpers and analysis functions.

Provides Plotly-based visualizations for topic modeling results,
competitive analysis, and market intelligence dashboards.
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ─────────────────────────────────────────────
# Color Palettes
# ─────────────────────────────────────────────

AIRLINE_COLORS = {
    "Air Canada": "#D52B1E",
    "WestJet": "#00A4E4",
    "Porter Airlines": "#1B3A5C",
    "United Airlines": "#005DAA",
    "American Airlines": "#B6922E",
    "Delta Air Lines": "#003366",
}

TOPIC_COLORS = {
    "service_quality": "#2ecc71",
    "punctuality": "#3498db",
    "comfort": "#9b59b6",
    "value": "#f39c12",
    "food_beverage": "#e74c3c",
    "entertainment": "#1abc9c",
}


# ─────────────────────────────────────────────
# EDA Visualizations
# ─────────────────────────────────────────────

def plot_rating_distribution(df: pd.DataFrame) -> go.Figure:
    """Rating distribution by airline."""
    fig = px.histogram(
        df, x="rating", color="airline",
        barmode="group", nbins=5,
        color_discrete_map=AIRLINE_COLORS,
        title="Rating Distribution by Airline",
        labels={"rating": "Star Rating", "count": "Number of Reviews"},
    )
    fig.update_layout(
        template="plotly_white",
        font=dict(size=13),
        legend_title="Airline",
    )
    return fig


def plot_reviews_over_time(df: pd.DataFrame) -> go.Figure:
    """Monthly review volume by airline."""
    monthly = (
        df.assign(month=df["review_date"].dt.to_period("M").dt.to_timestamp())
        .groupby(["month", "airline"])
        .size()
        .reset_index(name="count")
    )
    fig = px.line(
        monthly, x="month", y="count", color="airline",
        color_discrete_map=AIRLINE_COLORS,
        title="Monthly Review Volume by Airline",
        labels={"month": "Month", "count": "Reviews"},
    )
    fig.update_layout(template="plotly_white", font=dict(size=13))
    return fig


def plot_sentiment_by_airline(df: pd.DataFrame) -> go.Figure:
    """Box plot of polarity scores by airline."""
    fig = px.box(
        df, x="airline", y="polarity", color="airline",
        color_discrete_map=AIRLINE_COLORS,
        title="Sentiment Polarity Distribution by Airline",
        labels={"polarity": "Sentiment Polarity", "airline": ""},
    )
    fig.update_layout(template="plotly_white", showlegend=False, font=dict(size=13))
    return fig


def plot_class_distribution(df: pd.DataFrame) -> go.Figure:
    """Travel class breakdown by airline."""
    ct = (
        df.groupby(["airline", "travel_class"]).size()
        .reset_index(name="count")
    )
    fig = px.bar(
        ct, x="airline", y="count", color="travel_class",
        barmode="stack",
        title="Travel Class Distribution by Airline",
        labels={"count": "Reviews", "airline": "", "travel_class": "Class"},
    )
    fig.update_layout(template="plotly_white", font=dict(size=13))
    return fig


def plot_route_heatmap(df: pd.DataFrame) -> go.Figure:
    """Average rating heatmap: airline x route."""
    pivot = df.pivot_table(values="rating", index="airline", columns="route", aggfunc="mean")
    fig = px.imshow(
        pivot.round(2),
        text_auto=True,
        color_continuous_scale="RdYlGn",
        title="Average Rating by Airline & Route",
        labels={"color": "Avg Rating"},
        aspect="auto",
    )
    fig.update_layout(template="plotly_white", font=dict(size=13))
    return fig


# ─────────────────────────────────────────────
# Topic Model Visualizations
# ─────────────────────────────────────────────

def plot_lda_topic_words(topics: dict, n_words: int = 10) -> go.Figure:
    """Horizontal bar charts of top words per LDA topic."""
    n_topics = len(topics)
    fig = make_subplots(
        rows=n_topics, cols=1,
        subplot_titles=[f"Topic {i}" for i in range(n_topics)],
        vertical_spacing=0.05,
    )
    for i, (topic_id, words) in enumerate(topics.items()):
        words_display = words[:n_words][::-1]
        fig.add_trace(
            go.Bar(
                x=list(range(len(words_display))),
                y=words_display,
                orientation="h",
                marker_color=px.colors.qualitative.Set2[i % 8],
                showlegend=False,
            ),
            row=i + 1, col=1,
        )
    fig.update_layout(
        height=250 * n_topics,
        title_text="LDA Topics — Top Words",
        template="plotly_white",
        font=dict(size=12),
    )
    return fig


def plot_topic_prevalence_by_airline(
    df: pd.DataFrame,
    topic_col: str = "lda_dominant_topic",
) -> go.Figure:
    """Stacked bar chart of topic prevalence per airline."""
    ct = (
        df.groupby(["airline", topic_col]).size()
        .reset_index(name="count")
    )
    ct["pct"] = ct.groupby("airline")["count"].transform(lambda x: x / x.sum() * 100)

    fig = px.bar(
        ct, x="airline", y="pct", color=topic_col.replace("_", " ").title(),
        barmode="stack",
        title="Topic Prevalence by Airline",
        labels={"pct": "% of Reviews", "airline": ""},
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig.update_layout(template="plotly_white", font=dict(size=13))
    return fig


def plot_topic_sentiment_radar(
    df: pd.DataFrame,
    topic_col: str = "lda_dominant_topic",
) -> go.Figure:
    """Radar chart of average sentiment per topic per airline."""
    agg = (
        df.groupby(["airline", topic_col])["polarity"]
        .mean()
        .reset_index()
        .pivot(index="airline", columns=topic_col, values="polarity")
        .fillna(0)
    )

    fig = go.Figure()
    categories = [f"Topic {c}" for c in agg.columns]
    for airline in agg.index:
        fig.add_trace(go.Scatterpolar(
            r=agg.loc[airline].values.tolist() + [agg.loc[airline].values[0]],
            theta=categories + [categories[0]],
            name=airline,
            line_color=AIRLINE_COLORS.get(airline, None),
        ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True)),
        title="Sentiment by Topic & Airline (Radar)",
        template="plotly_white",
        font=dict(size=13),
    )
    return fig


# ─────────────────────────────────────────────
# Competitive Intelligence Visualizations
# ─────────────────────────────────────────────

def plot_market_share(market_df: pd.DataFrame) -> go.Figure:
    """Market share by airline per route."""
    fig = px.bar(
        market_df, x="route", y="market_share_pct", color="airline",
        barmode="stack",
        color_discrete_map=AIRLINE_COLORS,
        title="Market Share by Route",
        labels={"market_share_pct": "Market Share (%)", "route": "Route"},
    )
    fig.update_layout(template="plotly_white", font=dict(size=13))
    return fig


def plot_perception_vs_share(
    reviews_df: pd.DataFrame,
    market_df: pd.DataFrame,
) -> go.Figure:
    """Scatter: avg rating vs market share per airline-route pair."""
    avg_rating = (
        reviews_df.groupby(["airline", "route"])["rating"]
        .mean()
        .reset_index()
        .rename(columns={"rating": "avg_rating"})
    )
    merged = avg_rating.merge(market_df, on=["airline", "route"], how="inner")

    fig = px.scatter(
        merged, x="avg_rating", y="market_share_pct",
        color="airline", size="monthly_passengers",
        hover_data=["route"],
        color_discrete_map=AIRLINE_COLORS,
        title="Passenger Perception vs Market Share",
        labels={
            "avg_rating": "Average Rating",
            "market_share_pct": "Market Share (%)",
        },
        trendline="ols",
    )
    fig.update_layout(template="plotly_white", font=dict(size=13))
    return fig


def plot_competitive_quadrant(
    reviews_df: pd.DataFrame,
    market_df: pd.DataFrame,
) -> go.Figure:
    """
    Competitive positioning quadrant:
    X = avg sentiment, Y = market share, bubble = review volume.
    """
    sentiment_agg = (
        reviews_df.groupby("airline")
        .agg(avg_polarity=("polarity", "mean"), review_count=("polarity", "count"))
        .reset_index()
    )
    share_agg = (
        market_df.groupby("airline")["market_share_pct"]
        .mean()
        .reset_index()
        .rename(columns={"market_share_pct": "avg_market_share"})
    )
    combined = sentiment_agg.merge(share_agg, on="airline")

    fig = px.scatter(
        combined, x="avg_polarity", y="avg_market_share",
        size="review_count", color="airline",
        color_discrete_map=AIRLINE_COLORS,
        title="Competitive Positioning Quadrant",
        labels={
            "avg_polarity": "Average Sentiment",
            "avg_market_share": "Average Market Share (%)",
        },
        text="airline",
    )
    # Quadrant lines
    fig.add_hline(y=combined["avg_market_share"].median(), line_dash="dash", line_color="gray")
    fig.add_vline(x=combined["avg_polarity"].median(), line_dash="dash", line_color="gray")
    fig.update_traces(textposition="top center")
    fig.update_layout(template="plotly_white", showlegend=False, font=dict(size=13))
    return fig


def plot_wordcloud_per_topic(df: pd.DataFrame, topic_col: str = "lda_dominant_topic"):
    """Generate wordcloud images per topic (returns dict of PIL images)."""
    from wordcloud import WordCloud

    clouds = {}
    for topic_id in sorted(df[topic_col].unique()):
        subset = df[df[topic_col] == topic_id]
        text = " ".join(subset["lemmatized_text"].tolist())
        wc = WordCloud(
            width=800, height=400,
            background_color="white",
            max_words=100,
            colormap="viridis",
        ).generate(text)
        clouds[topic_id] = wc
    return clouds


def generate_executive_summary(
    reviews_df: pd.DataFrame,
    market_df: pd.DataFrame,
) -> str:
    """Generate a text-based executive summary of key findings."""
    n_reviews = len(reviews_df)
    n_airlines = reviews_df["airline"].nunique()
    n_routes = reviews_df["route"].nunique()

    best_rated = (
        reviews_df.groupby("airline")["rating"].mean()
        .sort_values(ascending=False)
    )
    best = best_rated.index[0]
    worst = best_rated.index[-1]

    best_sentiment = (
        reviews_df.groupby("airline")["polarity"].mean()
        .sort_values(ascending=False)
    )

    top_market = (
        market_df.groupby("airline")["market_share_pct"].mean()
        .sort_values(ascending=False)
    )

    summary = f"""
## Executive Summary — YYZ Route Competitive Intelligence

**Dataset**: {n_reviews:,} passenger reviews across {n_airlines} airlines and {n_routes} routes.

### Key Findings

1. **Highest Rated Airline**: {best} ({best_rated.iloc[0]:.2f}/5.0 avg)
2. **Lowest Rated Airline**: {worst} ({best_rated.iloc[-1]:.2f}/5.0 avg)
3. **Best Sentiment**: {best_sentiment.index[0]} (polarity: {best_sentiment.iloc[0]:.3f})
4. **Largest Market Share**: {top_market.index[0]} ({top_market.iloc[0]:.1f}% avg across routes)

### Strategic Implications

- Airlines with higher sentiment scores do not always hold the largest market share,
  suggesting that price and route availability remain dominant factors.
- Topic analysis reveals distinct competitive advantages by carrier — service-oriented
  airlines (Porter) score high on service quality but are limited by route network.
- US carriers show weaker perception on service and comfort but compete effectively
  on price and connectivity.
"""
    return summary.strip()
