# Competitive Market Share Analysis with NLP

## Overview

Analyze airline competitive positioning on YYZ routes using topic modeling (LDA and BERTopic) on simulated passenger reviews. The project extracts themes like service quality, punctuality, and comfort to understand perceived strengths and weaknesses by carrier and route.

## Objective

Quantify passenger perception differences between competing airlines on key YYZ routes, providing market intelligence for competitive strategy.

## Data

All data is **simulated**:

- **Passenger reviews**: Synthetic text reviews generated with controlled topics, sentiment distributions, and airline/route associations.
- **Review metadata**: Simulated ratings (1-5 stars), travel class, route, airline, and date.
- **Market context**: Generated market share data per route to correlate perception with actual traffic.

## Approach

1. Generate a corpus of synthetic airline reviews with embedded topic distributions and sentiment patterns.
2. Preprocess text: tokenization, stopword removal, lemmatization.
3. Apply LDA for interpretable topic extraction.
4. Apply BERTopic for neural topic modeling and compare with LDA results.
5. Analyze topic prevalence by airline and route.
6. Correlate sentiment and topics with simulated market share data.
7. Produce competitive intelligence visualizations per route.

## Impact

Combines NLP with market analysis to provide actionable intelligence on competitive positioning, a unique angle for aviation analytics.
