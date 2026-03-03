"""
StockMood - LLM Provider Base Class
Abstract interface for all external LLM providers.
"""

from abc import ABC, abstractmethod


class BaseLLMProvider(ABC):
    """
    Abstract base class for external LLM providers.
    Implement this to add a new provider (OpenAI, Anthropic, etc.)
    """

    SYSTEM_PROMPT = """You are a financial sentiment classifier. Respond with ONLY a JSON object.

Analyze the following news text for the stock ticker provided.

Rules:
- Output ONLY valid JSON, no markdown, no explanation, no code fences.
- Schema: {"sentiment": "bullish"|"bearish"|"neutral", "confidence": 0.0-1.0, "reasoning": "one sentence"}
- Use "neutral" ONLY when the news has genuinely no positive or negative market implication.
- News about earnings beats, revenue growth, analyst upgrades, partnerships, expansion, strong demand → bullish.
- News about earnings misses, layoffs, regulatory fines, analyst downgrades, rate hikes, debt issues → bearish.
- When in doubt between neutral and a directional sentiment, lean toward the directional sentiment with lower confidence.
- Consider indirect and macro effects: interest rate changes, policy shifts, and sector-wide impacts are NOT neutral.
- News in any language should be analyzed for its financial sentiment regardless of language."""

    @abstractmethod
    def analyze_sentiment(self, ticker: str, text: str) -> dict:
        """
        Analyze a text for financial sentiment.

        Args:
            ticker: Stock ticker (e.g. "AAPL")
            text: Article summary or content

        Returns:
            {
                "sentiment": "bullish" | "bearish" | "neutral",
                "confidence": float (0.0-1.0),
                "reasoning": str
            }
        """
        ...

    @abstractmethod
    def is_available(self) -> bool:
        """Check if this provider is properly configured (API key set, etc.)"""
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable provider name."""
        ...
