"""
StockMood - Aggregation Engine
Aggregates per-ticker sentiment with time-decay weighting and time-tagged narration.
Neutral articles are excluded from the directional score average.
"""

import logging
from datetime import datetime, timedelta

from config import get_config

logger = logging.getLogger(__name__)

# Time-decay tiers: (max_age, decay_factor, display_label)
_TIME_DECAY_TIERS = [
    (timedelta(hours=6),  1.00, "now"),
    (timedelta(hours=24), 0.85, "today"),
    (timedelta(days=3),   0.60, "3d ago"),
    (timedelta(days=7),   0.35, "7d ago"),
]
_STALE_DECAY = 0.15
_STALE_LABEL = "old"


def _compute_age(published_at: str | None, scraped_at: str | None) -> timedelta | None:
    """Parse timestamps and return the article age."""
    ts = published_at or scraped_at
    if not ts:
        return None
    try:
        if isinstance(ts, str):
            dt = datetime.fromisoformat(ts)
        else:
            dt = ts
        return datetime.now() - dt
    except (ValueError, TypeError):
        return None


def _get_time_decay_and_label(age: timedelta | None) -> tuple[float, str]:
    """Return (decay_factor, display_label) for the article age."""
    if age is None:
        return 0.50, "?"  # Unknown age — moderate weight
    for max_age, decay, label in _TIME_DECAY_TIERS:
        if age < max_age:
            return decay, label
    return _STALE_DECAY, _STALE_LABEL


def aggregate_ticker_sentiment(sentiments: list[dict]) -> dict:
    """
    Aggregate multiple sentiment results for a single ticker.

    Improvements over naive averaging:
      1. Neutral articles are excluded from the directional score average
      2. Directional scores are weighted by time-decay (newer = stronger)
      3. Detail string includes freshness labels

    Args:
        sentiments: list of dicts from sentiment_results table, each with:
            - sentiment_label, confidence, weighted_score, source_domain,
              published_at, scraped_at, etc.

    Returns:
        {
            "final_sentiment": "bullish" | "bearish" | "neutral",
            "final_score": float,
            "article_count": int,
            "bull_count": int,
            "bear_count": int,
            "neutral_count": int,
            "details": str,
        }
    """
    cfg = get_config()
    bullish_th = cfg.get("bullish_threshold", 0.15)
    bearish_th = cfg.get("bearish_threshold", -0.15)

    if not sentiments:
        return {
            "final_sentiment": "neutral",
            "final_score": 0.0,
            "article_count": 0,
            "bull_count": 0,
            "bear_count": 0,
            "neutral_count": 0,
            "details": "No articles analyzed.",
        }

    # Count by label
    bull_count = sum(1 for s in sentiments if s.get("sentiment_label") == "bullish")
    bear_count = sum(1 for s in sentiments if s.get("sentiment_label") == "bearish")
    neutral_count = sum(1 for s in sentiments if s.get("sentiment_label") == "neutral")
    article_count = len(sentiments)

    # --- Time-decay weighted average (directional only) ---
    decay_scores = []
    time_tags = {"bull": {}, "bear": {}, "neutral": 0}  # label→{freshness: count}

    for s in sentiments:
        label = s.get("sentiment_label", "neutral")
        age = _compute_age(s.get("published_at"), s.get("scraped_at"))
        decay, freshness = _get_time_decay_and_label(age)

        if label == "neutral":
            time_tags["neutral"] += 1
            continue  # Exclude from directional average

        # Apply time-decay to the weighted score
        raw_wscore = s.get("weighted_score", 0.0)
        decayed_score = raw_wscore * decay
        decay_scores.append(decayed_score)

        # Build time-tag info
        tag_key = "bull" if label == "bullish" else "bear"
        time_tags[tag_key][freshness] = time_tags[tag_key].get(freshness, 0) + 1

    # Compute final score
    if decay_scores:
        final_score = sum(decay_scores) / len(decay_scores)
    else:
        final_score = 0.0  # All neutral = genuinely neutral

    # Classify
    if final_score > bullish_th:
        final_sentiment = "bullish"
    elif final_score < bearish_th:
        final_sentiment = "bearish"
    else:
        final_sentiment = "neutral"

    # Build time-tagged detail string
    details_parts = []
    for tag_key, icon in [("bull", "bullish"), ("bear", "bearish")]:
        tags = time_tags[tag_key]
        if tags:
            tag_str = ", ".join(f"{count} [{lbl}]" for lbl, count in sorted(tags.items()))
            details_parts.append(f"{sum(tags.values())} {icon} ({tag_str})")
    if time_tags["neutral"] > 0:
        details_parts.append(f"{time_tags['neutral']} neutral")

    details = f"Score: {final_score:+.4f} ({', '.join(details_parts)})"

    return {
        "final_sentiment": final_sentiment,
        "final_score": round(final_score, 4),
        "article_count": article_count,
        "bull_count": bull_count,
        "bear_count": bear_count,
        "neutral_count": neutral_count,
        "details": details,
    }
