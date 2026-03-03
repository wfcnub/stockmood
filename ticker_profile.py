"""
StockMood - LLM-Based Ticker Profiling
Queries Gemini to auto-detect exchange, sector, company name, and related
macro keywords for a ticker. Results are cached in the DB.
"""

import json
import logging

from config import get_config
from database import get_db, get_ticker_profile, upsert_ticker_profile, delete_ticker_profile
from llm_providers import get_provider

logger = logging.getLogger(__name__)

_PROFILE_PROMPT = """Given the stock ticker "{ticker}", provide the following information as a JSON object.

1. "company_name": Full official company name (e.g. "Energi Mega Persada Tbk")
2. "exchange": Primary stock exchange code. Use one of: "JCI" (Jakarta Composite Index / IDX), "NYSE", "NASDAQ", "LSE", "HKEX", "TSE", or other standard codes.
3. "sector": Business sector (e.g. "Energy", "Banking", "Technology", "Telecommunications")
4. "industry": Specific industry (e.g. "Oil & Gas Exploration & Production")
5. "country": 2-letter ISO country code (e.g. "ID" for Indonesia, "US" for United States)
6. "related_keywords": A JSON array of 5-10 keywords/phrases for macro or sector news that would materially impact this stock's price. Think about commodities, geopolitical events, regulatory changes, and supply chain factors. Examples for an oil company: ["oil price", "crude oil", "OPEC", "aramco", "natural gas price", "energy sector", "oil production"]. Examples for a bank: ["interest rate", "BI rate", "credit growth", "banking sector", "loan default"]
7. "search_queries": A JSON array of 2-4 search terms to find news specifically about this company. Include the company name in the local language if applicable. Examples: ["energi mega persada", "ENRG saham", "ENRG IDX"]

Output ONLY valid JSON, no markdown, no code fences, no explanation."""


def generate_ticker_profile(ticker: str) -> dict | None:
    """
    Ask Gemini to identify a ticker's exchange, sector, and related keywords.
    Returns the profile dict, or None if the LLM call fails.
    """
    cfg = get_config()
    provider_name = cfg.get("llm_provider", "gemini")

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
            logger.warning(f"LLM provider '{provider_name}' not configured; cannot generate ticker profile")
            return None

        # Use the provider's client directly for a custom prompt
        prompt = _PROFILE_PROMPT.format(ticker=ticker)

        if provider_name == "gemini":
            client = provider._get_client()
            response = client.models.generate_content(
                model=provider._model_name,
                contents=prompt,
                config={
                    "temperature": 0.1,
                    "max_output_tokens": 500,
                },
            )
            raw_text = response.text.strip()
        elif provider_name == "openai":
            import openai
            client = openai.OpenAI(api_key=provider_kwargs.get("api_key"))
            response = client.chat.completions.create(
                model=provider_kwargs.get("model", "gpt-4o-mini"),
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=500,
            )
            raw_text = response.choices[0].message.content.strip()
        else:
            logger.warning(f"Unsupported provider '{provider_name}' for ticker profiling")
            return None

        # Clean potential markdown code fences
        if raw_text.startswith("```"):
            raw_text = raw_text.split("\n", 1)[-1]
            raw_text = raw_text.rsplit("```", 1)[0]
        raw_text = raw_text.strip()

        profile = json.loads(raw_text)

        # Validate required fields
        required = ["company_name", "exchange", "sector", "country"]
        for field in required:
            if field not in profile:
                logger.warning(f"Ticker profile missing required field: {field}")
                return None

        # Ensure list fields are actually lists
        for field in ("related_keywords", "search_queries"):
            if field not in profile or not isinstance(profile[field], list):
                profile[field] = []

        profile["profile_source"] = provider_name
        logger.info(
            f"Generated ticker profile for {ticker}: "
            f"{profile['company_name']} ({profile['exchange']}, {profile['country']})"
        )
        return profile

    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse ticker profile JSON for {ticker}: {e}")
        return None
    except Exception as e:
        logger.error(f"Failed to generate ticker profile for {ticker}: {e}")
        return None


def get_or_create_profile(ticker: str, conn=None) -> dict | None:
    """
    Get a cached profile, or generate one via LLM and cache it.
    If conn is provided, uses it directly; otherwise opens a new connection.
    """
    def _inner(c):
        profile = get_ticker_profile(c, ticker)
        if profile:
            logger.debug(f"Using cached profile for {ticker}: {profile['company_name']}")
            return profile

        logger.info(f"No cached profile for {ticker} — generating via LLM...")
        profile = generate_ticker_profile(ticker)
        if profile:
            upsert_ticker_profile(c, ticker, profile)
            c.commit()
            logger.info(f"Cached new profile for {ticker}")
            return profile

        logger.warning(f"Could not generate profile for {ticker}")
        return None

    if conn is not None:
        return _inner(conn)
    else:
        with get_db() as c:
            return _inner(c)


def reprofile_ticker(ticker: str, conn=None) -> dict | None:
    """Delete cached profile and regenerate. Used by the re-profile button."""
    def _inner(c):
        delete_ticker_profile(c, ticker)
        c.commit()
        logger.info(f"Deleted cached profile for {ticker}, regenerating...")
        profile = generate_ticker_profile(ticker)
        if profile:
            upsert_ticker_profile(c, ticker, profile)
            c.commit()
            return profile
        return None

    if conn is not None:
        return _inner(conn)
    else:
        with get_db() as c:
            return _inner(c)
