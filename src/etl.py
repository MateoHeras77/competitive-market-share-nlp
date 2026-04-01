"""
ETL module: Synthetic data generation and loading for airline review analysis.

Generates realistic passenger reviews with controlled topic distributions,
sentiment patterns, and airline/route associations for YYZ routes.
"""

import random
from pathlib import Path

import numpy as np
import pandas as pd
from faker import Faker

fake = Faker()
Faker.seed(42)
np.random.seed(42)
random.seed(42)

# --- Constants ---

AIRLINES = {
    "Air Canada": {"code": "AC", "type": "flag_carrier", "base_rating": 3.5},
    "WestJet": {"code": "WS", "type": "low_cost", "base_rating": 3.3},
    "Porter Airlines": {"code": "PD", "type": "regional", "base_rating": 3.8},
    "United Airlines": {"code": "UA", "type": "us_major", "base_rating": 3.0},
    "American Airlines": {"code": "AA", "type": "us_major", "base_rating": 3.1},
    "Delta Air Lines": {"code": "DL", "type": "us_major", "base_rating": 3.4},
}

ROUTES = {
    "YYZ-YVR": {"distance_km": 3361, "market": "domestic_long"},
    "YYZ-YUL": {"distance_km": 504, "market": "domestic_short"},
    "YYZ-YYC": {"distance_km": 2692, "market": "domestic_long"},
    "YYZ-ORD": {"distance_km": 703, "market": "transborder_short"},
    "YYZ-JFK": {"distance_km": 567, "market": "transborder_short"},
    "YYZ-LAX": {"distance_km": 3500, "market": "transborder_long"},
    "YYZ-LHR": {"distance_km": 5715, "market": "international"},
    "YYZ-MIA": {"distance_km": 2054, "market": "transborder_medium"},
}

# Which airlines operate which routes
AIRLINE_ROUTES = {
    "Air Canada": list(ROUTES.keys()),
    "WestJet": ["YYZ-YVR", "YYZ-YUL", "YYZ-YYC", "YYZ-ORD", "YYZ-LHR", "YYZ-MIA"],
    "Porter Airlines": ["YYZ-YUL", "YYZ-ORD", "YYZ-JFK", "YYZ-MIA"],
    "United Airlines": ["YYZ-ORD", "YYZ-JFK", "YYZ-LAX", "YYZ-LHR"],
    "American Airlines": ["YYZ-JFK", "YYZ-LAX", "YYZ-MIA", "YYZ-LHR"],
    "Delta Air Lines": ["YYZ-JFK", "YYZ-LAX", "YYZ-MIA", "YYZ-LHR"],
}

TRAVEL_CLASSES = ["Economy", "Premium Economy", "Business", "First"]
CLASS_WEIGHTS = [0.55, 0.20, 0.20, 0.05]

# Topic templates for review generation
TOPIC_TEMPLATES = {
    "service_quality": {
        "positive": [
            "The cabin crew was exceptional, very attentive and professional throughout the flight.",
            "Excellent customer service from check-in to landing. Staff went above and beyond.",
            "Flight attendants were friendly and responsive. Best service I have experienced.",
            "Ground staff at {origin} were incredibly helpful with my connection.",
            "The crew handled a difficult situation with grace. Truly impressed with the service.",
            "Outstanding service quality. The staff remembered my preferences from a previous flight.",
            "From boarding to deplaning, every interaction with the crew was pleasant and efficient.",
        ],
        "negative": [
            "Rude cabin crew, completely indifferent to passenger needs during the entire flight.",
            "Customer service was non-existent. Could not get help with a simple request.",
            "Staff at the gate were unhelpful and dismissive when I asked about the delay.",
            "Flight attendants seemed overwhelmed and ignored call buttons for extended periods.",
            "Terrible service recovery. Nobody apologized or offered compensation for the issues.",
            "The crew seemed disengaged and uninterested in providing any level of service.",
        ],
    },
    "punctuality": {
        "positive": [
            "Flight departed and arrived on time. Smooth and efficient operation.",
            "Impressed with the on-time performance. Boarding was swift and well-organized.",
            "Arrived 10 minutes early into {destination}. Excellent schedule reliability.",
            "Despite weather concerns, the airline managed to keep us on schedule.",
            "Consistent on-time performance on this route. Reliable airline for business travel.",
        ],
        "negative": [
            "Flight was delayed 3 hours with no explanation. Missed my connection entirely.",
            "Chronic delays on this route. This is the fourth time in a row departing late.",
            "Departed 90 minutes late due to mechanical issues. No proactive communication.",
            "Boarding process was chaotic, causing a 45-minute delay on an already late flight.",
            "Cancelled flight with only 2 hours notice. Rebooking was a nightmare.",
            "The delay cascade from {origin} ruined my entire travel schedule.",
        ],
    },
    "comfort": {
        "positive": [
            "Seats were comfortable with adequate legroom even in economy on this {route} flight.",
            "The {class_name} cabin was spacious and well-maintained. Slept like a baby.",
            "New aircraft with modern interiors. The seats and cabin felt fresh and clean.",
            "Surprisingly comfortable for a {market_type} route. Good seat pitch and recline.",
            "The lie-flat seats in business class were perfect for the overnight to {destination}.",
        ],
        "negative": [
            "Cramped seats with barely any legroom. Uncomfortable for the {route} route length.",
            "Seat was broken and would not recline. Maintenance clearly lacking.",
            "Old aircraft with worn out seats. The cabin felt dated and dirty.",
            "Economy seats are punishing on longer routes. Need to upgrade or avoid this airline.",
            "No personal entertainment screens on a 5-hour flight. Unacceptable in 2025.",
            "The seat cushion was completely flat. My back was aching after the first hour.",
        ],
    },
    "value": {
        "positive": [
            "Great value for money. Competitive pricing on the {route} route with decent service.",
            "The fare was reasonable and included meals and baggage. No hidden fees.",
            "Best price-to-quality ratio among carriers on this route from YYZ.",
            "Loyalty program offers real value. Status benefits made the experience worthwhile.",
            "Affordable {class_name} upgrade made a huge difference. Smart pricing strategy.",
        ],
        "negative": [
            "Overpriced for what you get. Competitors offer much better value on {route}.",
            "Nickel-and-dimed for everything. Baggage fees, seat selection, even water costs extra.",
            "The fare was steep and the experience did not match the premium price.",
            "Loyalty program devaluation is frustrating. Points are worth less every year.",
            "Hidden fees pushed the total cost way beyond the advertised fare.",
        ],
    },
    "food_beverage": {
        "positive": [
            "Meal service was surprisingly good. Fresh ingredients and tasty options.",
            "Excellent wine selection in {class_name}. The catering has improved significantly.",
            "Loved the local Canadian menu options. The smoked salmon was outstanding.",
            "Complimentary snacks and beverages throughout the flight. Generous for economy.",
            "The pre-order meal option worked perfectly. Got exactly what I wanted.",
        ],
        "negative": [
            "Food was inedible. Cold, tasteless, and the portions were tiny.",
            "No complimentary meals on a 4-hour flight. Only overpriced buy-on-board options.",
            "Ran out of meal choices one hour into service. Had to take whatever was left.",
            "The quality of catering has deteriorated dramatically over the past year.",
            "Paid for a premium meal and received something barely above airline standards.",
        ],
    },
    "entertainment": {
        "positive": [
            "Great IFE system with a huge selection of movies, shows, and music.",
            "WiFi worked reliably throughout the flight. Could work and stream without issues.",
            "Touchscreen was responsive and the content library was recently updated.",
            "Free streaming to personal devices is a nice touch. Good content variety.",
            "The entertainment system made the long flight to {destination} fly by.",
        ],
        "negative": [
            "No seatback screens and the WiFi was too slow to stream anything.",
            "Entertainment system crashed twice during the flight and was never fixed.",
            "Outdated movie selection. Most titles were over a year old.",
            "WiFi was advertised but not working. No compensation offered.",
            "The IFE screen was scratched and dim. Could barely see the content.",
        ],
    },
}

# Airline-specific topic sentiment biases (higher = more positive reviews for that topic)
AIRLINE_TOPIC_BIAS = {
    "Air Canada": {
        "service_quality": 0.55, "punctuality": 0.50, "comfort": 0.55,
        "value": 0.40, "food_beverage": 0.60, "entertainment": 0.65,
    },
    "WestJet": {
        "service_quality": 0.60, "punctuality": 0.55, "comfort": 0.45,
        "value": 0.65, "food_beverage": 0.40, "entertainment": 0.35,
    },
    "Porter Airlines": {
        "service_quality": 0.75, "punctuality": 0.60, "comfort": 0.65,
        "value": 0.70, "food_beverage": 0.70, "entertainment": 0.30,
    },
    "United Airlines": {
        "service_quality": 0.35, "punctuality": 0.45, "comfort": 0.40,
        "value": 0.35, "food_beverage": 0.45, "entertainment": 0.55,
    },
    "American Airlines": {
        "service_quality": 0.40, "punctuality": 0.40, "comfort": 0.45,
        "value": 0.40, "food_beverage": 0.50, "entertainment": 0.50,
    },
    "Delta Air Lines": {
        "service_quality": 0.55, "punctuality": 0.55, "comfort": 0.55,
        "value": 0.45, "food_beverage": 0.55, "entertainment": 0.60,
    },
}


def _fill_template(template: str, route: str, travel_class: str) -> str:
    """Fill placeholders in a review template."""
    origin, destination = route.split("-")
    market_type = ROUTES[route]["market"].replace("_", " ")
    return template.format(
        origin=origin,
        destination=destination,
        route=route,
        class_name=travel_class,
        market_type=market_type,
    )


def _generate_single_review(
    airline: str, route: str, travel_class: str
) -> dict:
    """Generate a single synthetic review with embedded topics."""
    biases = AIRLINE_TOPIC_BIAS[airline]
    topics = list(TOPIC_TEMPLATES.keys())

    # Each review covers 1-3 topics
    n_topics = np.random.choice([1, 2, 3], p=[0.3, 0.45, 0.25])
    selected_topics = np.random.choice(topics, size=n_topics, replace=False)

    review_parts = []
    review_topics = []
    sentiments = []

    for topic in selected_topics:
        positive_prob = biases[topic]
        is_positive = np.random.random() < positive_prob
        sentiment = "positive" if is_positive else "negative"

        templates = TOPIC_TEMPLATES[topic][sentiment]
        template = np.random.choice(templates)
        review_parts.append(_fill_template(template, route, travel_class))
        review_topics.append(topic)
        sentiments.append(1.0 if is_positive else -1.0)

    review_text = " ".join(review_parts)

    # Rating correlated with sentiment
    avg_sentiment = np.mean(sentiments)
    base = AIRLINES[airline]["base_rating"]
    raw_rating = base + avg_sentiment * 1.2 + np.random.normal(0, 0.3)
    rating = int(np.clip(round(raw_rating), 1, 5))

    return {
        "review_id": fake.uuid4()[:12],
        "airline": airline,
        "airline_code": AIRLINES[airline]["code"],
        "route": route,
        "origin": route.split("-")[0],
        "destination": route.split("-")[1],
        "travel_class": travel_class,
        "rating": rating,
        "review_text": review_text,
        "review_date": fake.date_between(start_date="-2y", end_date="today").isoformat(),
        "topics": ",".join(review_topics),
        "avg_sentiment": round(avg_sentiment, 3),
    }


def generate_reviews(n_reviews: int = 5000) -> pd.DataFrame:
    """
    Generate a synthetic corpus of airline passenger reviews.

    Parameters
    ----------
    n_reviews : int
        Total number of reviews to generate.

    Returns
    -------
    pd.DataFrame
        DataFrame with review text, metadata, and embedded topic labels.
    """
    reviews = []
    for _ in range(n_reviews):
        airline = np.random.choice(list(AIRLINES.keys()))
        route = np.random.choice(AIRLINE_ROUTES[airline])
        travel_class = np.random.choice(TRAVEL_CLASSES, p=CLASS_WEIGHTS)
        reviews.append(_generate_single_review(airline, route, travel_class))

    df = pd.DataFrame(reviews)
    df["review_date"] = pd.to_datetime(df["review_date"])
    return df.sort_values("review_date").reset_index(drop=True)


def generate_market_share() -> pd.DataFrame:
    """
    Generate simulated market share data per route.

    Returns
    -------
    pd.DataFrame
        Market share percentages by airline and route.
    """
    records = []
    for route in ROUTES:
        airlines_on_route = [a for a, r in AIRLINE_ROUTES.items() if route in r]
        n = len(airlines_on_route)

        # Generate random shares that sum to 100
        raw = np.random.dirichlet(np.ones(n) * 2) * 100
        shares = np.round(raw, 1)
        shares[-1] = round(100 - shares[:-1].sum(), 1)  # ensure sum = 100

        for airline, share in zip(airlines_on_route, shares):
            records.append({
                "route": route,
                "airline": airline,
                "airline_code": AIRLINES[airline]["code"],
                "market_share_pct": share,
                "monthly_passengers": int(share * np.random.randint(800, 3000)),
                "avg_fare_usd": round(
                    ROUTES[route]["distance_km"] * np.random.uniform(0.08, 0.15)
                    + np.random.normal(50, 20),
                    2,
                ),
            })

    return pd.DataFrame(records)


def save_raw_data(
    reviews: pd.DataFrame,
    market: pd.DataFrame,
    data_dir: str = "data/raw",
) -> None:
    """Save generated datasets to CSV."""
    path = Path(data_dir)
    path.mkdir(parents=True, exist_ok=True)
    reviews.to_csv(path / "reviews.csv", index=False)
    market.to_csv(path / "market_share.csv", index=False)
    print(f"Saved {len(reviews)} reviews and {len(market)} market records to {path}/")


def load_raw_data(data_dir: str = "data/raw") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load raw datasets from CSV."""
    path = Path(data_dir)
    reviews = pd.read_csv(path / "reviews.csv", parse_dates=["review_date"])
    market = pd.read_csv(path / "market_share.csv")
    return reviews, market
