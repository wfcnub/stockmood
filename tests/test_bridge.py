"""Tests for the hybrid bridge neutral recheck logic."""

import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bridge import should_recheck_neutral


class TestShouldRecheckNeutral:
    def test_non_neutral_returns_false(self):
        """Non-neutral labels should never trigger recheck."""
        result = {
            "sentiment_label": "bullish",
            "raw_scores": {"positive": 0.7, "negative": 0.1, "neutral": 0.2},
        }
        assert should_recheck_neutral(result) is False

    def test_neutral_with_low_scores_returns_false(self):
        """Neutral with genuinely low directional scores → no recheck."""
        result = {
            "sentiment_label": "neutral",
            "raw_scores": {"positive": 0.1, "negative": 0.1, "neutral": 0.8},
        }
        assert should_recheck_neutral(result) is False

    def test_neutral_with_high_positive_returns_true(self):
        """Neutral but with strong positive signal → should recheck."""
        result = {
            "sentiment_label": "neutral",
            "raw_scores": {"positive": 0.35, "negative": 0.05, "neutral": 0.60},
        }
        assert should_recheck_neutral(result) is True

    def test_neutral_with_high_negative_returns_true(self):
        """Neutral but with strong negative signal → should recheck."""
        result = {
            "sentiment_label": "neutral",
            "raw_scores": {"positive": 0.05, "negative": 0.30, "neutral": 0.65},
        }
        assert should_recheck_neutral(result) is True

    def test_custom_threshold(self):
        """Custom threshold should be respected."""
        result = {
            "sentiment_label": "neutral",
            "raw_scores": {"positive": 0.20, "negative": 0.10, "neutral": 0.70},
        }
        assert should_recheck_neutral(result, threshold=0.15) is True
        assert should_recheck_neutral(result, threshold=0.25) is False

    def test_missing_raw_scores(self):
        """Missing raw_scores should not crash."""
        result = {"sentiment_label": "neutral"}
        assert should_recheck_neutral(result) is False
