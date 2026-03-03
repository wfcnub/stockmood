"""
StockMood - Hybrid LLM Bridge
Routes sentiment analysis between local FinBERT and external LLM based on confidence.
Includes Ollama-based local summarization to minimize external LLM tokens.
"""

import json
import logging

import requests

from config import get_config, NEUTRAL_RECHECK_THRESHOLD
from llm_providers import get_provider

logger = logging.getLogger(__name__)


def should_use_external_llm(confidence: float) -> bool:
    """Check if confidence is below the threshold, requiring external LLM."""
    cfg = get_config()
    threshold = cfg.get("local_confidence_threshold", 0.70)
    return confidence < threshold


def should_recheck_neutral(local_result: dict, threshold: float = NEUTRAL_RECHECK_THRESHOLD) -> bool:
    """
    Recheck via external LLM if FinBERT says neutral but raw scores
    show meaningful directional signal.

    Returns True if raw positive or negative score >= threshold.
    """
    if local_result.get("sentiment_label") != "neutral":
        return False
    raw = local_result.get("raw_scores", {})
    return raw.get("positive", 0) >= threshold or raw.get("negative", 0) >= threshold


def summarize_with_ollama(text: str, max_words: int = 200) -> str | None:
    """
    Summarize an article locally using Ollama to reduce tokens
    before sending to external LLM.

    Returns the summary, or None if Ollama is unavailable.
    """
    cfg = get_config()
    model = cfg.get("ollama_model", "mistral")
    base_url = "http://localhost:11434"

    prompt = (
        f"Summarize the following financial news article in under {max_words} words. "
        f"Focus on the key facts, market impact, and any price/earnings data. "
        f"Output ONLY the summary, no headers or bullet points.\n\n"
        f"Article:\n{text[:3000]}"
    )

    try:
        resp = requests.post(
            f"{base_url}/api/generate",
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.3, "num_predict": 300},
            },
            timeout=60,
        )
        resp.raise_for_status()
        data = resp.json()
        summary = data.get("response", "").strip()
        if summary:
            logger.info(f"Ollama summary: {len(text)} chars → {len(summary)} chars ({len(summary.split())} words)")
            return summary
    except requests.ConnectionError:
        logger.warning("Ollama is not running at localhost:11434. Skipping local summarization.")
    except Exception as e:
        logger.warning(f"Ollama summarization failed: {e}")

    return None


def analyze_with_external_llm(
    ticker: str,
    text: str,
    use_ollama_summary: bool = True,
) -> dict:
    """
    Full hybrid bridge pipeline:
      1. (Optional) Summarize with Ollama to reduce tokens
      2. Send to configured external LLM provider
      3. Parse JSON response

    Returns:
        {
            "sentiment_label": "bullish" | "bearish" | "neutral",
            "confidence": float,
            "reasoning": str,
            "method": "external_llm",
        }
    """
    cfg = get_config()
    provider_name = cfg.get("llm_provider", "gemini")

    # Step 1: Summarize locally if possible
    analysis_text = text
    if use_ollama_summary and text and len(text) > 500:
        summary = summarize_with_ollama(text)
        if summary:
            analysis_text = summary

    # Step 2: Get the LLM provider
    provider_kwargs = {}
    if provider_name == "gemini":
        provider_kwargs = {
            "api_key": cfg.get("gemini_api_key"),
            "model": cfg.get("gemini_model"),
        }
    elif provider_name == "openai":
        provider_kwargs = {
            "api_key": cfg.get("openai_api_key"),
            "model": cfg.get("openai_model"),
        }

    try:
        provider = get_provider(provider_name, **provider_kwargs)

        if not provider.is_available():
            logger.warning(f"LLM provider '{provider_name}' is not configured (missing API key)")
            return {
                "sentiment_label": "neutral",
                "confidence": 0.0,
                "reasoning": "External LLM not configured",
                "method": "external_llm_unavailable",
            }

        # Step 3: Analyze
        result = provider.analyze_sentiment(ticker, analysis_text)

        return {
            "sentiment_label": result.get("sentiment", "neutral"),
            "confidence": result.get("confidence", 0.0),
            "reasoning": result.get("reasoning", ""),
            "method": f"external_llm_{provider_name}",
        }

    except Exception as e:
        logger.error(f"External LLM analysis failed: {e}")
        return {
            "sentiment_label": "neutral",
            "confidence": 0.0,
            "reasoning": f"Error: {e}",
            "method": "external_llm_error",
        }
