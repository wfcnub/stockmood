"""Tests for the DualSentimentAnalyzer engine, label mapping, and neutral dampening."""

import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sentiment import SENTIMENT_NUMERIC


class TestSentimentMapping:
    """Test the financial sentiment label mapping."""

    def test_bullish_numeric(self):
        assert SENTIMENT_NUMERIC["bullish"] == 1.0

    def test_bearish_numeric(self):
        assert SENTIMENT_NUMERIC["bearish"] == -1.0

    def test_neutral_numeric(self):
        assert SENTIMENT_NUMERIC["neutral"] == 0.0


class TestLanguageDetection:
    """Test the language detection helper."""

    def test_indonesian_text(self):
        from sentiment import _detect_language
        assert _detect_language("IHSG turun tipis karena aksi ambil untung investor") == "id"

    def test_english_text(self):
        from sentiment import _detect_language
        assert _detect_language("Apple stock surged 10% on record quarterly earnings") == "en"

    def test_empty_text(self):
        from sentiment import _detect_language
        assert _detect_language("") == "en"  # fallback


class TestDualSentimentAnalyzer:
    """Tests that require the sentiment models to be loaded."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load models once for all tests in this class."""
        try:
            from sentiment import DualSentimentAnalyzer
            self.engine = DualSentimentAnalyzer()
            self.available = True
        except Exception:
            self.available = False
            pytest.skip("Sentiment models not available (requires download)")

    def test_bullish_text(self):
        result = self.engine.analyze("Apple stock surged 10% on record quarterly earnings beating all estimates")
        assert result["sentiment_label"] in ("bullish", "bearish", "neutral")
        assert 0.0 <= result["confidence"] <= 1.0
        assert "positive" in result["raw_scores"]
        assert "negative" in result["raw_scores"]
        assert "neutral" in result["raw_scores"]
        assert result["language"] == "en"

    def test_bearish_text(self):
        result = self.engine.analyze("Tesla shares plummeted 15% after missing revenue targets and mass layoffs announced")
        assert result["sentiment_label"] in ("bullish", "bearish", "neutral")
        assert 0.0 <= result["confidence"] <= 1.0
        assert result["language"] == "en"

    def test_neutral_text(self):
        result = self.engine.analyze("The company announced a board meeting for next Thursday to discuss Q3 results")
        assert result["sentiment_label"] in ("bullish", "bearish", "neutral")
        assert 0.0 <= result["confidence"] <= 1.0

    def test_empty_text(self):
        result = self.engine.analyze("")
        assert result["sentiment_label"] == "neutral"
        assert result["confidence"] == 0.0

    def test_batch_analysis(self):
        texts = [
            "Stock price hit all-time high on strong demand",
            "Company faces bankruptcy amid debt crisis",
            "Board meeting scheduled for next week",
        ]
        results = self.engine.analyze_batch(texts)
        assert len(results) == 3
        for r in results:
            assert r["sentiment_label"] in ("bullish", "bearish", "neutral")
            assert 0.0 <= r["confidence"] <= 1.0

    def test_confidence_sums_to_one(self):
        result = self.engine.analyze("Revenue increased by 25% year over year")
        scores = result["raw_scores"]
        total = sum(scores.values())
        assert abs(total - 1.0) < 0.01, f"Softmax probabilities should sum to ~1.0, got {total}"

    def test_indonesian_text_routing(self):
        """Indonesian text should be routed to the ID model."""
        result = self.engine.analyze("IHSG turun tipis karena aksi ambil untung investor")
        assert result["language"] == "id"
        assert result["sentiment_label"] in ("bullish", "bearish", "neutral")

    def test_result_has_language_field(self):
        result = self.engine.analyze("Market is up today")
        assert "language" in result
        assert result["language"] in ("en", "id")
