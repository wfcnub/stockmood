"""
StockMood - OpenAI LLM Provider
Stub implementation for easy addition.
"""

import json
import logging
import os

from llm_providers.base import BaseLLMProvider

logger = logging.getLogger(__name__)


class OpenAIProvider(BaseLLMProvider):
    """OpenAI (GPT-4o-mini, etc.) provider."""

    def __init__(self, api_key: str | None = None, model: str | None = None, **kwargs):
        self._api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self._model_name = model or "gpt-4o-mini"
        self._client = None

    def _get_client(self):
        if self._client is None:
            try:
                from openai import OpenAI
                self._client = OpenAI(api_key=self._api_key)
            except ImportError:
                raise ImportError(
                    "openai package not installed. Run: pip install openai"
                )
        return self._client

    @property
    def name(self) -> str:
        return f"OpenAI ({self._model_name})"

    def is_available(self) -> bool:
        return bool(self._api_key and self._api_key != "your_openai_api_key_here")

    def analyze_sentiment(self, ticker: str, text: str) -> dict:
        """Send text to OpenAI for sentiment analysis."""
        client = self._get_client()

        user_prompt = f"Ticker: {ticker}\nText: {text}"

        try:
            response = client.chat.completions.create(
                model=self._model_name,
                messages=[
                    {"role": "system", "content": self.SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.1,
                max_tokens=150,
            )

            raw_text = response.choices[0].message.content.strip()
            # Clean potential markdown code fences
            if raw_text.startswith("```"):
                raw_text = raw_text.split("\n", 1)[-1]
                raw_text = raw_text.rsplit("```", 1)[0]
            raw_text = raw_text.strip()

            result = json.loads(raw_text)

            sentiment = result.get("sentiment", "neutral").lower()
            if sentiment not in ("bullish", "bearish", "neutral"):
                sentiment = "neutral"

            confidence = float(result.get("confidence", 0.5))
            confidence = max(0.0, min(1.0, confidence))

            return {
                "sentiment": sentiment,
                "confidence": round(confidence, 4),
                "reasoning": result.get("reasoning", ""),
            }

        except json.JSONDecodeError as e:
            logger.error(f"OpenAI returned non-JSON response: {e}")
            return {"sentiment": "neutral", "confidence": 0.0, "reasoning": "Parse error"}
        except Exception as e:
            logger.error(f"OpenAI API error: {e}")
            return {"sentiment": "neutral", "confidence": 0.0, "reasoning": str(e)}
