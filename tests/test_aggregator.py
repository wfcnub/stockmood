"""Tests for the aggregation engine with time-decay and neutral exclusion."""

import pytest
import sys
import os
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aggregator import aggregate_ticker_sentiment


class TestAggregation:
    def test_all_bullish(self):
        sentiments = [
            {"sentiment_label": "bullish", "confidence": 0.9, "weighted_score": 0.8,
             "published_at": datetime.now().isoformat()},
            {"sentiment_label": "bullish", "confidence": 0.85, "weighted_score": 0.7,
             "published_at": datetime.now().isoformat()},
            {"sentiment_label": "bullish", "confidence": 0.75, "weighted_score": 0.6,
             "published_at": datetime.now().isoformat()},
        ]
        result = aggregate_ticker_sentiment(sentiments)
        assert result["final_sentiment"] == "bullish"
        assert result["final_score"] > 0.15
        assert result["bull_count"] == 3
        assert result["bear_count"] == 0

    def test_all_bearish(self):
        sentiments = [
            {"sentiment_label": "bearish", "confidence": 0.9, "weighted_score": -0.8,
             "published_at": datetime.now().isoformat()},
            {"sentiment_label": "bearish", "confidence": 0.8, "weighted_score": -0.7,
             "published_at": datetime.now().isoformat()},
        ]
        result = aggregate_ticker_sentiment(sentiments)
        assert result["final_sentiment"] == "bearish"
        assert result["final_score"] < -0.15
        assert result["bear_count"] == 2

    def test_conflicting_cancels_out(self):
        sentiments = [
            {"sentiment_label": "bullish", "confidence": 0.8, "weighted_score": 0.5,
             "published_at": datetime.now().isoformat()},
            {"sentiment_label": "bearish", "confidence": 0.8, "weighted_score": -0.5,
             "published_at": datetime.now().isoformat()},
        ]
        result = aggregate_ticker_sentiment(sentiments)
        assert result["final_sentiment"] == "neutral"
        assert abs(result["final_score"]) <= 0.15

    def test_weighted_majority(self):
        sentiments = [
            {"sentiment_label": "bullish", "confidence": 0.95, "weighted_score": 0.9,
             "published_at": datetime.now().isoformat()},  # Tier 1
            {"sentiment_label": "bearish", "confidence": 0.6, "weighted_score": -0.2,
             "published_at": datetime.now().isoformat()},   # Tier 3
            {"sentiment_label": "neutral", "confidence": 0.5, "weighted_score": 0.0},
        ]
        result = aggregate_ticker_sentiment(sentiments)
        # Weighted average should favor the strong bullish
        assert result["final_sentiment"] == "bullish"

    def test_empty_sentiments(self):
        result = aggregate_ticker_sentiment([])
        assert result["final_sentiment"] == "neutral"
        assert result["final_score"] == 0.0
        assert result["article_count"] == 0

    def test_counts(self):
        sentiments = [
            {"sentiment_label": "bullish", "weighted_score": 0.5,
             "published_at": datetime.now().isoformat()},
            {"sentiment_label": "bullish", "weighted_score": 0.3,
             "published_at": datetime.now().isoformat()},
            {"sentiment_label": "bearish", "weighted_score": -0.4,
             "published_at": datetime.now().isoformat()},
            {"sentiment_label": "neutral", "weighted_score": 0.0},
        ]
        result = aggregate_ticker_sentiment(sentiments)
        assert result["article_count"] == 4
        assert result["bull_count"] == 2
        assert result["bear_count"] == 1
        assert result["neutral_count"] == 1

    def test_neutrals_excluded_from_average(self):
        """Neutral articles should NOT dilute the directional score."""
        # 1 strong bullish + 5 neutrals
        sentiments = [
            {"sentiment_label": "bullish", "confidence": 0.9, "weighted_score": 0.8,
             "published_at": datetime.now().isoformat()},
        ]
        # Add 5 neutrals
        for _ in range(5):
            sentiments.append({"sentiment_label": "neutral", "weighted_score": 0.0})
        result = aggregate_ticker_sentiment(sentiments)
        # Without neutral exclusion, score would be 0.8/6 ≈ 0.13 (below threshold)
        # With neutral exclusion, score should be 0.8/1 * decay ≈ 0.8 (above threshold)
        assert result["final_sentiment"] == "bullish"
        assert result["final_score"] > 0.15

    def test_time_decay_older_articles(self):
        """Older articles should have reduced impact on the score."""
        now = datetime.now()
        sentiments = [
            {"sentiment_label": "bullish", "confidence": 0.9, "weighted_score": 0.8,
             "published_at": (now - timedelta(days=10)).isoformat()},  # old → decayed
        ]
        result = aggregate_ticker_sentiment(sentiments)
        # Score should be decayed: 0.8 * 0.15 = 0.12 — below bullish threshold
        assert result["final_score"] < 0.8

    def test_details_string_has_time_tags(self):
        """Details string should include freshness labels."""
        sentiments = [
            {"sentiment_label": "bullish", "confidence": 0.9, "weighted_score": 0.8,
             "published_at": datetime.now().isoformat()},
        ]
        result = aggregate_ticker_sentiment(sentiments)
        assert "Score:" in result["details"]
        assert "[" in result["details"]  # Should have time tags in brackets
