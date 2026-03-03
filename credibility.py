"""
StockMood - Dynamic Source Credibility Scorer
Computes dynamic weights based on tier, recency, consistency, and engagement.
"""

import logging
from datetime import datetime, timedelta
from urllib.parse import urlparse

from config import (
    SOURCE_REGISTRY,
    TIER_BASE_WEIGHTS,
    UNKNOWN_TIER,
    UNKNOWN_BASE_WEIGHT,
    get_config,
)

logger = logging.getLogger(__name__)

# Numeric mapping for weighted scoring (duplicated here to avoid
# importing sentiment.py which requires torch/transformers at import time)
SENTIMENT_NUMERIC = {
    "bullish": 1.0,
    "bearish": -1.0,
    "neutral": 0.0,
}


def extract_domain(url: str) -> str:
    """Extract root domain from a URL."""
    try:
        parsed = urlparse(url)
        domain = parsed.netloc.lower()
        # Remove 'www.' prefix
        if domain.startswith("www."):
            domain = domain[4:]
        return domain
    except Exception:
        return ""


def get_source_info(domain: str) -> dict:
    """Look up a domain in the source registry."""
    cfg = get_config()
    registry = cfg.get("source_registry", SOURCE_REGISTRY)

    if domain in registry:
        info = registry[domain]
        return {
            "tier": info["tier"],
            "label": info.get("label", domain),
            "base_weight": TIER_BASE_WEIGHTS.get(info["tier"], UNKNOWN_BASE_WEIGHT),
        }

    # Check if any registered domain is a substring (e.g. "finance.yahoo.com" → "yahoo.com")
    for reg_domain, info in registry.items():
        if domain.endswith(reg_domain) or reg_domain.endswith(domain):
            return {
                "tier": info["tier"],
                "label": info.get("label", domain),
                "base_weight": TIER_BASE_WEIGHTS.get(info["tier"], UNKNOWN_BASE_WEIGHT),
            }

    # Unknown domain
    return {
        "tier": UNKNOWN_TIER,
        "label": domain,
        "base_weight": UNKNOWN_BASE_WEIGHT,
    }


def compute_recency_bonus(published_at: str | datetime | None) -> float:
    """
    Recency bonus: newer articles get higher weight.
    +0.10 if < 6 hours old
    +0.05 if < 24 hours old
    +0.00 otherwise
    """
    if published_at is None:
        return 0.0

    if isinstance(published_at, str):
        try:
            published_at = datetime.fromisoformat(published_at)
        except (ValueError, TypeError):
            return 0.0

    age = datetime.now() - published_at
    if age < timedelta(hours=6):
        return 0.10
    elif age < timedelta(hours=24):
        return 0.05
    return 0.0


def compute_engagement_bonus(engagement: dict | None) -> float:
    """
    Engagement bonus for social sources (Twitter, Reddit, Stockbit).
    Based on likes, retweets, comments.
    Max bonus: +0.15
    """
    if not engagement:
        return 0.0

    likes = engagement.get("likes", 0)
    retweets = engagement.get("retweets", 0)
    comments = engagement.get("comments", 0)

    total_engagement = likes + (retweets * 2) + comments

    if total_engagement >= 1000:
        return 0.15
    elif total_engagement >= 500:
        return 0.10
    elif total_engagement >= 100:
        return 0.05
    return 0.0


def compute_consistency_bonus(
    source_domain: str,
    ticker: str,
    current_sentiment: str,
    past_sentiments: list[dict] | None = None,
) -> float:
    """
    Consistency bonus: +0.10 if this source's past sentiment on the ticker
    aligns with its current sentiment (i.e., it has a track record).

    past_sentiments: list of dicts with keys 'source_domain' and 'sentiment_label'
    """
    if not past_sentiments:
        return 0.0

    # Filter to same source
    source_history = [
        s for s in past_sentiments
        if s.get("source_domain") == source_domain
    ]

    if len(source_history) < 2:
        return 0.0

    # Count how many past sentiments match the current one
    matching = sum(1 for s in source_history if s.get("sentiment_label") == current_sentiment)
    ratio = matching / len(source_history)

    if ratio >= 0.7:
        return 0.10
    elif ratio >= 0.5:
        return 0.05
    return 0.0


def compute_dynamic_weight(
    url: str,
    published_at: str | datetime | None = None,
    engagement: dict | None = None,
    ticker: str | None = None,
    current_sentiment: str | None = None,
    past_sentiments: list[dict] | None = None,
) -> tuple[float, dict]:
    """
    Compute the dynamic credibility weight for an article.

    Returns:
        (dynamic_weight, details_dict)

    dynamic_weight is clamped to [0.1, 1.0]
    """
    domain = extract_domain(url)
    source_info = get_source_info(domain)
    base = source_info["base_weight"]

    recency = compute_recency_bonus(published_at)
    engage = compute_engagement_bonus(engagement)
    consistency = 0.0
    if ticker and current_sentiment:
        consistency = compute_consistency_bonus(domain, ticker, current_sentiment, past_sentiments)

    raw_weight = base + recency + engage + consistency
    # Clamp to [0.1, 1.0]
    dynamic_weight = max(0.1, min(1.0, raw_weight))

    details = {
        "domain": domain,
        "tier": source_info["tier"],
        "label": source_info["label"],
        "base_weight": base,
        "recency_bonus": recency,
        "engagement_bonus": engage,
        "consistency_bonus": consistency,
        "dynamic_weight": round(dynamic_weight, 4),
    }

    return round(dynamic_weight, 4), details


def compute_weighted_score(
    sentiment_label: str,
    confidence: float,
    dynamic_weight: float,
) -> float:
    """
    Final weighted sentiment score.

    Formula: sentiment_numeric × dynamic_weight × confidence

    Returns float in range [-1.0, 1.0]
    """
    numeric = SENTIMENT_NUMERIC.get(sentiment_label, 0.0)
    return round(numeric * dynamic_weight * confidence, 4)
