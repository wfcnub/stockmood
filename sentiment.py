"""
StockMood - Dual-Model Financial Sentiment Engine
Uses ProsusAI/finbert for English and w11wo/indonesian-roberta-base-sentiment-classifier
for Bahasa Indonesia.
Applies neutral dampening and margin override to reduce false-neutral classifications.
"""

import logging
from functools import lru_cache

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from config import FINBERT_MODEL, INDONESIAN_SENTIMENT_MODEL, NEUTRAL_DAMPEN_FACTOR

logger = logging.getLogger(__name__)

# Map FinBERT labels → financial sentiment
_FINBERT_LABEL_MAP = {
    "positive": "bullish",
    "negative": "bearish",
    "neutral": "neutral",
}

# Map for the Indonesian RoBERTa model (uses same labels but can be different casing)
_ID_SENTIMENT_LABEL_MAP = {
    "positive": "bullish",
    "negative": "bearish",
    "neutral": "neutral",
}

# Numeric mapping for weighted scoring
SENTIMENT_NUMERIC = {
    "bullish": 1.0,
    "bearish": -1.0,
    "neutral": 0.0,
}


def _detect_language(text: str) -> str:
    """
    Detect whether text is Indonesian or English.
    Returns 'id' for Indonesian, 'en' for everything else.
    """
    try:
        from langdetect import detect
        lang = detect(text)
        if lang in ("id", "ms"):  # Indonesian or Malay (very similar)
            return "id"
        return "en"
    except Exception:
        return "en"


class _FinBERTModel:
    """Wrapper for ProsusAI/finbert (English financial sentiment)."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        logger.info(f"Loading FinBERT model [en]: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval()
        self._build_label_map()
        logger.info(f"FinBERT [en] loaded — labels: {self._labels}")

    def _build_label_map(self):
        """
        Build label list from model config.
        ProsusAI/finbert uses: {0: 'positive', 1: 'negative', 2: 'neutral'}
        """
        id2label = getattr(self.model.config, "id2label", None)
        if id2label:
            self._labels = [id2label[i].lower() for i in sorted(id2label.keys())]
        else:
            self._labels = ["positive", "negative", "neutral"]

    def predict(self, text: str) -> dict[str, float]:
        """Run inference and return raw probability scores."""
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        )
        with torch.no_grad():
            outputs = self.model(**inputs)

        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        return {
            label: round(prob.item(), 4)
            for label, prob in zip(self._labels, probs[0])
        }


class _IndonesianSentimentModel:
    """
    Wrapper for w11wo/indonesian-roberta-base-sentiment-classifier.
    Trained on a larger Indonesian sentiment dataset (SmSA) and performs
    significantly better on Indonesian text than finbert-indonesia.
    """

    def __init__(self, model_name: str):
        self.model_name = model_name
        logger.info(f"Loading Indonesian sentiment model [id]: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval()
        self._build_label_map()
        logger.info(f"Indonesian sentiment [id] loaded — labels: {self._labels}")

    def _build_label_map(self):
        """
        Build label list from model config.
        Handles various label formats: 'positive'/'negative'/'neutral',
        'LABEL_0'/'LABEL_1'/'LABEL_2', etc.
        """
        id2label = getattr(self.model.config, "id2label", None)
        if id2label:
            raw_labels = [id2label[i].lower() for i in sorted(id2label.keys())]
        else:
            raw_labels = ["positive", "neutral", "negative"]

        # Normalize labels
        normalized = []
        for label in raw_labels:
            if label in ("positive", "negative", "neutral"):
                normalized.append(label)
            elif label in ("label_0", "label_1", "label_2"):
                # Attempt standard mapping; may need adjustment per model
                # For w11wo model: typically LABEL_0=positive, LABEL_1=neutral, LABEL_2=negative
                mapping = {"label_0": "positive", "label_1": "neutral", "label_2": "negative"}
                normalized.append(mapping.get(label, label))
            else:
                # Keep as-is and handle at score time
                normalized.append(label)

        self._labels = normalized
        logger.info(f"Indonesian model label mapping: {dict(enumerate(self._labels))}")

    def predict(self, text: str) -> dict[str, float]:
        """Run inference and return raw probability scores."""
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        )
        with torch.no_grad():
            outputs = self.model(**inputs)

        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        scores = {
            label: round(prob.item(), 4)
            for label, prob in zip(self._labels, probs[0])
        }

        # Ensure we always have positive/negative/neutral keys
        result = {
            "positive": scores.get("positive", 0.0),
            "negative": scores.get("negative", 0.0),
            "neutral": scores.get("neutral", 0.0),
        }
        return result


class DualSentimentAnalyzer:
    """
    Dual-model financial sentiment analyzer.

    - English text → ProsusAI/finbert
    - Bahasa Indonesia text → w11wo/indonesian-roberta-base-sentiment-classifier
    - Applies neutral dampening and margin override

    Outputs:
      - sentiment_label: bullish | bearish | neutral
      - confidence: 0.0–1.0
      - raw_scores: {positive: float, negative: float, neutral: float}
      - language: 'en' | 'id'
    """

    def __init__(
        self,
        en_model: str = FINBERT_MODEL,
        id_model: str = INDONESIAN_SENTIMENT_MODEL,
        neutral_dampen: float = NEUTRAL_DAMPEN_FACTOR,
    ):
        self._en = _FinBERTModel(en_model)
        self._id = _IndonesianSentimentModel(id_model)
        self._neutral_dampen = neutral_dampen

    def analyze(self, text: str) -> dict:
        """
        Analyze a single text for financial sentiment.

        Returns:
            {
                "sentiment_label": "bullish" | "bearish" | "neutral",
                "confidence": float (0.0-1.0),
                "raw_scores": {"positive": float, "negative": float, "neutral": float},
                "language": "en" | "id",
            }
        """
        if not text or not text.strip():
            return {
                "sentiment_label": "neutral",
                "confidence": 0.0,
                "raw_scores": {"positive": 0.0, "negative": 0.0, "neutral": 1.0},
                "language": "en",
            }

        # Detect language and pick model
        lang = _detect_language(text)
        if lang == "id":
            model = self._id
            label_map = _ID_SENTIMENT_LABEL_MAP
        else:
            model = self._en
            label_map = _FINBERT_LABEL_MAP

        # Get raw scores
        scores = model.predict(text)

        # --- Neutral dampening ---
        # Reduce the neutral score so directional signals can win in close calls
        original_neutral = scores.get("neutral", 0.0)
        scores["neutral"] = round(original_neutral * self._neutral_dampen, 4)

        # --- Pick top label ---
        top_label = max(scores, key=scores.get)

        # --- Margin override ---
        # If neutral still wins but combined sentiment mass exceeds it,
        # switch to the dominant directional label
        if top_label == "neutral":
            pos = scores.get("positive", 0.0)
            neg = scores.get("negative", 0.0)
            sent_mass = pos + neg
            if sent_mass > scores["neutral"]:
                top_label = "positive" if pos >= neg else "negative"

        confidence = scores[top_label]
        sentiment_label = label_map.get(top_label, "neutral")

        return {
            "sentiment_label": sentiment_label,
            "confidence": round(confidence, 4),
            "raw_scores": {
                "positive": scores.get("positive", 0.0),
                "negative": scores.get("negative", 0.0),
                "neutral": round(original_neutral, 4),  # report the original neutral
            },
            "language": lang,
        }

    def analyze_batch(self, texts: list[str]) -> list[dict]:
        """Analyze multiple texts. Returns list of results in same order."""
        results = []
        for text in texts:
            try:
                results.append(self.analyze(text))
            except Exception as e:
                logger.error(f"Error analyzing text: {e}")
                results.append({
                    "sentiment_label": "neutral",
                    "confidence": 0.0,
                    "raw_scores": {"positive": 0.0, "negative": 0.0, "neutral": 1.0},
                    "language": "en",
                })
        return results


# ---------------------------------------------------------------------------
# Backward-compatible aliases
# ---------------------------------------------------------------------------
DualFinBERTSentiment = DualSentimentAnalyzer
FinBERTSentiment = DualSentimentAnalyzer

# ---------------------------------------------------------------------------
# Singleton access
# ---------------------------------------------------------------------------
_instance: DualSentimentAnalyzer | None = None


def get_sentiment_engine() -> DualSentimentAnalyzer:
    """Get or create the singleton dual sentiment engine."""
    global _instance
    if _instance is None:
        _instance = DualSentimentAnalyzer()
    return _instance
