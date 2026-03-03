"""Tests for the dynamic credibility scorer."""

import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from credibility import (
    extract_domain,
    get_source_info,
    compute_recency_bonus,
    compute_engagement_bonus,
    compute_consistency_bonus,
    compute_dynamic_weight,
    compute_weighted_score,
)
from datetime import datetime, timedelta


class TestExtractDomain:
    def test_simple_url(self):
        assert extract_domain("https://www.reuters.com/article/123") == "reuters.com"

    def test_no_www(self):
        assert extract_domain("https://bloomberg.com/news/x") == "bloomberg.com"

    def test_subdomain(self):
        assert extract_domain("https://finance.yahoo.com/quote/AAPL") == "finance.yahoo.com"

    def test_invalid_url(self):
        assert extract_domain("not a url") == ""


class TestGetSourceInfo:
    def test_tier1_source(self):
        info = get_source_info("reuters.com")
        assert info["tier"] == 1
        assert info["base_weight"] == 1.0

    def test_tier2_source(self):
        info = get_source_info("cnbc.com")
        assert info["tier"] == 2
        assert info["base_weight"] == 0.75

    def test_tier3_source(self):
        info = get_source_info("reddit.com")
        assert info["tier"] == 3
        assert info["base_weight"] == 0.5

    def test_ihsg_source(self):
        info = get_source_info("cnbcindonesia.com")
        assert info["tier"] == 2

    def test_unknown_domain(self):
        info = get_source_info("unknownblog.xyz")
        assert info["tier"] == 3
        assert info["base_weight"] == 0.4

    def test_subdomain_match(self):
        info = get_source_info("finance.yahoo.com")
        assert info["tier"] == 2


class TestRecencyBonus:
    def test_very_recent(self):
        recent = datetime.now() - timedelta(hours=2)
        assert compute_recency_bonus(recent) == 0.10

    def test_recent(self):
        recent = datetime.now() - timedelta(hours=12)
        assert compute_recency_bonus(recent) == 0.05

    def test_old(self):
        old = datetime.now() - timedelta(days=3)
        assert compute_recency_bonus(old) == 0.0

    def test_none(self):
        assert compute_recency_bonus(None) == 0.0

    def test_iso_string(self):
        recent = (datetime.now() - timedelta(hours=1)).isoformat()
        assert compute_recency_bonus(recent) == 0.10


class TestEngagementBonus:
    def test_high_engagement(self):
        assert compute_engagement_bonus({"likes": 500, "retweets": 300, "comments": 50}) == 0.15

    def test_medium_engagement(self):
        assert compute_engagement_bonus({"likes": 300, "retweets": 100, "comments": 50}) == 0.10

    def test_low_engagement(self):
        assert compute_engagement_bonus({"likes": 50, "retweets": 30, "comments": 10}) == 0.05

    def test_no_engagement(self):
        assert compute_engagement_bonus(None) == 0.0

    def test_empty_engagement(self):
        assert compute_engagement_bonus({}) == 0.0


class TestConsistencyBonus:
    def test_consistent_source(self):
        past = [
            {"source_domain": "reuters.com", "sentiment_label": "bullish"},
            {"source_domain": "reuters.com", "sentiment_label": "bullish"},
            {"source_domain": "reuters.com", "sentiment_label": "bullish"},
        ]
        bonus = compute_consistency_bonus("reuters.com", "AAPL", "bullish", past)
        assert bonus == 0.10

    def test_inconsistent_source(self):
        past = [
            {"source_domain": "reddit.com", "sentiment_label": "bullish"},
            {"source_domain": "reddit.com", "sentiment_label": "bearish"},
            {"source_domain": "reddit.com", "sentiment_label": "neutral"},
        ]
        bonus = compute_consistency_bonus("reddit.com", "AAPL", "bullish", past)
        assert bonus == 0.0

    def test_no_history(self):
        bonus = compute_consistency_bonus("reuters.com", "AAPL", "bullish", [])
        assert bonus == 0.0


class TestDynamicWeight:
    def test_tier1_recent(self):
        published = (datetime.now() - timedelta(hours=1)).isoformat()
        weight, details = compute_dynamic_weight(
            url="https://reuters.com/article/test",
            published_at=published,
        )
        # Base 1.0 + recency 0.1 = 1.1 → clamped to 1.0
        assert weight == 1.0
        assert details["tier"] == 1

    def test_tier3_no_bonuses(self):
        weight, details = compute_dynamic_weight(
            url="https://unknownblog.xyz/post/123",
        )
        assert weight == 0.4
        assert details["tier"] == 3

    def test_weight_clamped_min(self):
        # Even the worst case should be at least 0.1
        weight, _ = compute_dynamic_weight(url="https://spam.example.com/x")
        assert weight >= 0.1


class TestWeightedScore:
    def test_bullish_tier1(self):
        score = compute_weighted_score("bullish", 0.85, 1.0)
        assert score == 0.85

    def test_bearish_tier2(self):
        score = compute_weighted_score("bearish", 0.90, 0.75)
        assert score == pytest.approx(-0.675, abs=0.001)

    def test_neutral(self):
        score = compute_weighted_score("neutral", 0.95, 1.0)
        assert score == 0.0

    def test_low_confidence(self):
        score = compute_weighted_score("bullish", 0.3, 0.5)
        assert score == 0.15
