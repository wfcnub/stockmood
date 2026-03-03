"""
StockMood - Hybrid Local-First Stock Sentiment Crawler
Configuration Module

All settings here are defaults. They can be overridden by:
  1. data/user_config.json (set via Streamlit GUI)
  2. Environment variables
"""

import json
import os
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = DATA_DIR / "stockmood.db"
USER_CONFIG_PATH = DATA_DIR / "user_config.json"
DATA_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Default Watchlist
# ---------------------------------------------------------------------------
DEFAULT_WATCHLIST: list[str] = ["BBCA", "BMRI", "TLKM", "BBRI", "ASII"]

# ---------------------------------------------------------------------------
# Source Registry  (base tiers – dynamic weights are computed at runtime)
# ---------------------------------------------------------------------------
SOURCE_REGISTRY: dict[str, dict] = {
    # Tier 1: Global Finance / Official
    "reuters.com":          {"tier": 1, "label": "Reuters"},
    "bloomberg.com":        {"tier": 1, "label": "Bloomberg"},
    "ft.com":               {"tier": 1, "label": "Financial Times"},
    "wsj.com":              {"tier": 1, "label": "Wall Street Journal"},
    "idx.co.id":            {"tier": 1, "label": "IDX Official"},
    # Tier 2: General / Regional News
    "cnbc.com":             {"tier": 2, "label": "CNBC"},
    "yahoo.com":            {"tier": 2, "label": "Yahoo Finance"},
    "finance.yahoo.com":    {"tier": 2, "label": "Yahoo Finance"},
    "marketwatch.com":      {"tier": 2, "label": "MarketWatch"},
    "cnbcindonesia.com":    {"tier": 2, "label": "CNBC Indonesia"},
    "bisnis.com":           {"tier": 2, "label": "Bisnis.com"},
    "kontan.co.id":         {"tier": 2, "label": "Kontan"},
    "investing.com":        {"tier": 2, "label": "Investing.com"},
    # Tier 3: Social / Blogs
    "reddit.com":           {"tier": 3, "label": "Reddit"},
    "seekingalpha.com":     {"tier": 3, "label": "Seeking Alpha"},
    "x.com":                {"tier": 3, "label": "X (Twitter)"},
    "twitter.com":          {"tier": 3, "label": "X (Twitter)"},
    "stockbit.com":         {"tier": 3, "label": "Stockbit"},
    "medium.com":           {"tier": 3, "label": "Medium"},
}

# Tier → base weight (used by credibility scorer before dynamic bonuses)
TIER_BASE_WEIGHTS: dict[int, float] = {
    1: 1.00,
    2: 0.75,
    3: 0.50,
}

# Unknown domain fallback
UNKNOWN_TIER = 3
UNKNOWN_BASE_WEIGHT = 0.40

# ---------------------------------------------------------------------------
# Local NLP
# ---------------------------------------------------------------------------
FINBERT_MODEL = "ProsusAI/finbert"
INDONESIAN_SENTIMENT_MODEL = "w11wo/indonesian-roberta-base-sentiment-classifier"
NEUTRAL_DAMPEN_FACTOR: float = 0.85
NEUTRAL_RECHECK_THRESHOLD: float = 0.25

# ---------------------------------------------------------------------------
# Hybrid Bridge
# ---------------------------------------------------------------------------
LOCAL_CONFIDENCE_THRESHOLD: float = 0.70

# LLM Provider: "gemini" | "openai" | "anthropic"
LLM_PROVIDER: str = "gemini"
GEMINI_MODEL: str = "gemini-2.0-flash"
OPENAI_MODEL: str = "gpt-4o-mini"

# Local summarization
OLLAMA_MODEL: str = "mistral"
OLLAMA_BASE_URL: str = "http://localhost:11434"

# ---------------------------------------------------------------------------
# Aggregation thresholds
# ---------------------------------------------------------------------------
BULLISH_THRESHOLD: float = 0.15
BEARISH_THRESHOLD: float = -0.15

# ---------------------------------------------------------------------------
# Scraper settings
# ---------------------------------------------------------------------------
SCRAPE_MAX_ARTICLES_PER_SOURCE: int = 10
SCRAPE_REQUEST_DELAY: float = 1.0  # seconds between requests

# Date range filter for scraped articles.
# Options: "this_month" | "1_month" | "3_months"
#   this_month — only articles from the 1st of the current month
#   1_month    — articles from 1 month ago until now
#   3_months   — articles from 3 months ago until now
SCRAPE_DATE_RANGE: str = "1_month"

SCRAPE_DATE_RANGE_OPTIONS: dict[str, str] = {
    "this_month": "This month only",
    "1_month": "Last 1 month",
    "3_months": "Last 3 months",
}

USER_AGENTS: list[str] = [
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (X11; Linux x86_64; rv:121.0) Gecko/20100101 Firefox/121.0",
]


# ---------------------------------------------------------------------------
# Date Range Helper
# ---------------------------------------------------------------------------
def get_scrape_cutoff_date(date_range: str | None = None) -> datetime:
    """
    Return the earliest datetime for articles based on the date range setting.
    """
    from datetime import datetime, timedelta

    if date_range is None:
        date_range = SCRAPE_DATE_RANGE

    now = datetime.now()

    if date_range == "this_month":
        return now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    elif date_range == "3_months":
        # Go back 3 months (handle month underflow)
        month = now.month - 3
        year = now.year
        while month <= 0:
            month += 12
            year -= 1
        return now.replace(year=year, month=month, day=1, hour=0, minute=0, second=0, microsecond=0)
    else:  # "1_month" (default)
        month = now.month - 1
        year = now.year
        if month <= 0:
            month += 12
            year -= 1
        return now.replace(year=year, month=month, day=1, hour=0, minute=0, second=0, microsecond=0)


# ---------------------------------------------------------------------------
# User Config Overrides (from Streamlit GUI)
# ---------------------------------------------------------------------------
def load_user_config() -> dict:
    """Load user overrides from JSON file."""
    if USER_CONFIG_PATH.exists():
        try:
            with open(USER_CONFIG_PATH, "r") as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            return {}
    return {}


def save_user_config(config: dict) -> None:
    """Save user overrides to JSON file."""
    with open(USER_CONFIG_PATH, "w") as f:
        json.dump(config, f, indent=2)


def get_config() -> dict:
    """
    Merge defaults with user overrides.
    Returns a dict with all active settings.
    """
    user = load_user_config()
    return {
        "watchlist": user.get("watchlist", DEFAULT_WATCHLIST),
        "source_registry": user.get("source_registry", SOURCE_REGISTRY),
        "tier_base_weights": user.get("tier_base_weights", TIER_BASE_WEIGHTS),
        "local_confidence_threshold": user.get("local_confidence_threshold", LOCAL_CONFIDENCE_THRESHOLD),
        "llm_provider": user.get("llm_provider", LLM_PROVIDER),
        "gemini_model": user.get("gemini_model", GEMINI_MODEL),
        "openai_model": user.get("openai_model", OPENAI_MODEL),
        "ollama_model": user.get("ollama_model", OLLAMA_MODEL),
        "bullish_threshold": user.get("bullish_threshold", BULLISH_THRESHOLD),
        "bearish_threshold": user.get("bearish_threshold", BEARISH_THRESHOLD),
        "scrape_date_range": user.get("scrape_date_range", SCRAPE_DATE_RANGE),
        "gemini_api_key": user.get("gemini_api_key", os.getenv("GEMINI_API_KEY", "")),
        "openai_api_key": user.get("openai_api_key", os.getenv("OPENAI_API_KEY", "")),
    }
