"""
StockMood - Google Gemini LLM Provider
"""

import json
import logging
import os

from llm_providers.base import BaseLLMProvider

logger = logging.getLogger(__name__)


class GeminiProvider(BaseLLMProvider):
    """Google Gemini (generative AI) provider."""

    def __init__(self, api_key: str | None = None, model: str | None = None, **kwargs):
        self._api_key = api_key or os.getenv("GEMINI_API_KEY", "")
        self._model_name = model or "gemini-2.0-flash"
        self._client = None

    def _get_client(self):
        if self._client is None:
            try:
                from google import genai
                self._client = genai.Client(api_key=self._api_key)
            except ImportError:
                raise ImportError(
                    "google-genai package not installed. Run: pip install google-genai"
                )
        return self._client

    @property
    def name(self) -> str:
        return f"Google Gemini ({self._model_name})"

    def is_available(self) -> bool:
        return bool(self._api_key and self._api_key != "your_gemini_api_key_here")

    def analyze_sentiment(self, ticker: str, text: str) -> dict:
        """Send text to Gemini for sentiment analysis."""
        client = self._get_client()

        user_prompt = f"Ticker: {ticker}\nText: {text}"

        try:
            response = client.models.generate_content(
                model=self._model_name,
                contents=user_prompt,
                config={
                    "system_instruction": self.SYSTEM_PROMPT,
                    "temperature": 0.1,
                    "max_output_tokens": 150,
                },
            )

            raw_text = response.text.strip()
            # Clean potential markdown code fences
            if raw_text.startswith("```"):
                raw_text = raw_text.split("\n", 1)[-1]
                raw_text = raw_text.rsplit("```", 1)[0]
            raw_text = raw_text.strip()

            result = json.loads(raw_text)

            # Normalize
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
            logger.error(f"Gemini returned non-JSON response: {e}")
            return {"sentiment": "neutral", "confidence": 0.0, "reasoning": "Parse error"}
        except Exception as e:
            logger.error(f"Gemini API error: {e}")
            return {"sentiment": "neutral", "confidence": 0.0, "reasoning": str(e)}
