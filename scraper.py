"""
StockMood - Scraper Engine
Fetches news articles from RSS feeds, HTML pages, and social sources.
Uses ticker profiles for locale-aware scraping and relevance filtering.
"""

import logging
import random
import re
import time
from datetime import datetime
from urllib.parse import quote_plus, urlparse

import feedparser
import requests
from bs4 import BeautifulSoup

from config import (
    SCRAPE_MAX_ARTICLES_PER_SOURCE,
    SCRAPE_DATE_RANGE,
    SCRAPE_REQUEST_DELAY,
    USER_AGENTS,
    get_config,
    get_scrape_cutoff_date,
)
from credibility import extract_domain, get_source_info

logger = logging.getLogger(__name__)


def _get_headers() -> dict:
    """Random User-Agent header."""
    return {
        "User-Agent": random.choice(USER_AGENTS),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9,id;q=0.8",
    }


def _safe_request(url: str, timeout: int = 15) -> requests.Response | None:
    """Make a safe HTTP GET request with error handling."""
    try:
        resp = requests.get(url, headers=_get_headers(), timeout=timeout)
        resp.raise_for_status()
        return resp
    except Exception as e:
        logger.warning(f"Request failed for {url}: {e}")
        return None


# ---------------------------------------------------------------------------
# Date Parsing & Filtering
# ---------------------------------------------------------------------------
def _parse_article_date(date_str: str | None) -> datetime | None:
    """
    Try to parse an article's published_at into a datetime.
    Handles ISO format, RFC 2822, and common variations.
    Returns None if unparseable.
    """
    if not date_str:
        return None
    # Try ISO format first (most common for our articles)
    for fmt in (
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M:%S.%f",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d",
    ):
        try:
            return datetime.strptime(date_str[:len(fmt) + 3], fmt)
        except (ValueError, IndexError):
            continue
    # Try dateutil as fallback
    try:
        from dateutil.parser import parse as dateutil_parse
        return dateutil_parse(date_str, ignoretz=True)
    except Exception:
        pass
    return None


def _filter_by_date(articles: list[dict], date_range: str | None = None) -> list[dict]:
    """
    Filter articles to only include those within the configured date range.
    Articles without a parseable date are KEPT (benefit of the doubt).
    """
    cutoff = get_scrape_cutoff_date(date_range)
    kept = []
    dropped = 0
    for article in articles:
        pub_dt = _parse_article_date(article.get("published_at"))
        if pub_dt is None:
            # No date — keep it (can't filter)
            kept.append(article)
        elif pub_dt >= cutoff:
            kept.append(article)
        else:
            dropped += 1
    if dropped > 0:
        logger.info(f"Date filter ({date_range}): dropped {dropped} articles older than {cutoff.date()}")
    return kept


# ---------------------------------------------------------------------------
# Relevance Filtering
# ---------------------------------------------------------------------------
def _is_relevant_article(ticker: str, title: str, profile: dict | None = None) -> bool:
    """
    Check if an article title is actually about the requested ticker.
    Uses the ticker profile's company name and search queries for matching.
    Returns True if relevant, False if it should be filtered out.
    """
    if not title:
        return False

    title_lower = title.lower()
    ticker_lower = ticker.lower()

    # Direct ticker mention (e.g., "ENRG" in title)
    if ticker_lower in title_lower:
        return True

    if profile:
        # Check company name
        company_name = profile.get("company_name", "")
        if company_name:
            # Match on significant parts of the company name
            name_parts = [p.lower() for p in company_name.split() if len(p) > 2]
            # If at least 2 name parts match, it's relevant
            matches = sum(1 for part in name_parts if part in title_lower)
            if matches >= 2:
                return True
            # Single-word match for very distinctive names
            if company_name.lower() in title_lower:
                return True

        # Check search queries from profile
        for query in profile.get("search_queries", []):
            if query.lower() in title_lower:
                return True

    return False


# ---------------------------------------------------------------------------
# RSS Feed Scraping
# ---------------------------------------------------------------------------
def scrape_google_news_rss(
    ticker: str,
    profile: dict | None = None,
    max_results: int = SCRAPE_MAX_ARTICLES_PER_SOURCE,
    date_range: str | None = None,
) -> list[dict]:
    """
    Scrape Google News RSS for a ticker.
    Uses profile for locale-aware querying (Indonesian vs English).
    Applies date range via Google's 'after:' search operator.
    """
    clean_ticker = ticker.replace("$", "")
    country = (profile or {}).get("country", "US")

    # Compute Google's after: date parameter
    cutoff = get_scrape_cutoff_date(date_range)
    after_str = cutoff.strftime("%Y-%m-%d")

    # Build locale-aware query
    if country == "ID":
        # Indonesian ticker — search in Indonesian
        company_name = (profile or {}).get("company_name", "")
        if company_name:
            query = quote_plus(f"{company_name} after:{after_str}")
        else:
            query = quote_plus(f"saham {clean_ticker} after:{after_str}")
        rss_url = f"https://news.google.com/rss/search?q={query}&hl=id&gl=ID&ceid=ID:id"
    else:
        query = quote_plus(f"{clean_ticker} stock after:{after_str}")
        rss_url = f"https://news.google.com/rss/search?q={query}&hl=en&gl=US&ceid=US:en"

    logger.info(f"Fetching Google News RSS for: {ticker} (country={country})")
    feed = feedparser.parse(rss_url, request_headers=_get_headers())

    articles = []
    for entry in feed.entries[:max_results]:
        source_url = entry.get("link", "")
        title = entry.get("title", "")
        published = entry.get("published", "")

        pub_date = None
        if published:
            try:
                pub_struct = entry.get("published_parsed")
                if pub_struct:
                    pub_date = datetime(*pub_struct[:6]).isoformat()
            except Exception:
                pub_date = published

        domain = extract_domain(source_url)
        source_info = get_source_info(domain)

        articles.append({
            "ticker": ticker,
            "title": title,
            "source_url": source_url,
            "source_domain": domain,
            "source_tier": source_info["tier"],
            "published_at": pub_date,
            "content": None,
            "is_macro": False,
        })

    logger.info(f"Found {len(articles)} articles from Google News RSS for {ticker}")
    return articles


def scrape_yahoo_finance_rss(
    ticker: str,
    profile: dict | None = None,
    max_results: int = SCRAPE_MAX_ARTICLES_PER_SOURCE,
) -> list[dict]:
    """
    Scrape Yahoo Finance RSS for a specific ticker.
    Appends .JK suffix for JCI tickers.
    """
    clean_ticker = ticker.replace("$", "").replace("^", "")
    exchange = (profile or {}).get("exchange", "")

    # Append exchange suffix for Yahoo Finance
    if exchange == "JCI":
        yahoo_ticker = f"{clean_ticker}.JK"
    elif exchange == "LSE":
        yahoo_ticker = f"{clean_ticker}.L"
    elif exchange == "HKEX":
        yahoo_ticker = f"{clean_ticker}.HK"
    else:
        yahoo_ticker = clean_ticker

    rss_url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={yahoo_ticker}&region=US&lang=en-US"

    logger.info(f"Fetching Yahoo Finance RSS for: {yahoo_ticker}")
    feed = feedparser.parse(rss_url, request_headers=_get_headers())

    articles = []
    for entry in feed.entries[:max_results]:
        source_url = entry.get("link", "")
        title = entry.get("title", "")
        summary = entry.get("summary", "")
        published = entry.get("published", "")

        pub_date = None
        if published:
            try:
                pub_struct = entry.get("published_parsed")
                if pub_struct:
                    pub_date = datetime(*pub_struct[:6]).isoformat()
            except Exception:
                pub_date = published

        domain = extract_domain(source_url)
        source_info = get_source_info(domain)

        articles.append({
            "ticker": ticker,
            "title": title,
            "source_url": source_url,
            "source_domain": domain,
            "source_tier": source_info["tier"],
            "published_at": pub_date,
            "content": summary or None,
            "is_macro": False,
        })

    logger.info(f"Found {len(articles)} articles from Yahoo Finance RSS for {ticker}")
    return articles


# ---------------------------------------------------------------------------
# IHSG-Specific Scraping
# ---------------------------------------------------------------------------
def _extract_date_from_url(url: str) -> str | None:
    """
    Try to extract a publication date from the URL path.
    Many Indonesian news sites embed dates in URLs:
      - cnbcindonesia.com/market/20260301120000-17-123456/...
      - kontan.co.id/news/saham-bbca-naik (no date, returns None)
    """
    # Pattern: 8+ digits that start with 202x
    match = re.search(r"(202[4-9]\d{4,10})", url)
    if match:
        date_str = match.group(1)[:8]  # Take first 8 chars: YYYYMMDD
        try:
            dt = datetime.strptime(date_str, "%Y%m%d")
            return dt.isoformat()
        except ValueError:
            pass
    return None


def _extract_date_from_element(parent_el) -> str | None:
    """Try to extract date from a <time> tag or date-styled element near a headline."""
    if parent_el is None:
        return None

    # Look for a <time> tag
    time_tag = parent_el.find("time")
    if time_tag:
        dt_attr = time_tag.get("datetime")
        if dt_attr:
            return dt_attr
        text = time_tag.get_text(strip=True)
        if text:
            return text

    # Look for elements with date-related classes
    date_el = parent_el.find(class_=re.compile(r"date|time|published", re.I))
    if date_el:
        return date_el.get_text(strip=True)

    return None


def scrape_ihsg_sources(
    ticker: str,
    profile: dict | None = None,
    max_results: int = SCRAPE_MAX_ARTICLES_PER_SOURCE,
) -> list[dict]:
    """Scrape Indonesian financial news for IHSG-related tickers."""
    clean_ticker = ticker.replace("$", "").replace("^", "")

    # Use profile search queries if available, otherwise just the ticker
    search_terms = [clean_ticker]
    if profile:
        company_name = profile.get("company_name", "")
        if company_name:
            search_terms.append(company_name)

    articles = []

    # CNBC Indonesia
    for term in search_terms[:2]:  # Limit to avoid too many requests
        try:
            search_url = f"https://www.cnbcindonesia.com/search?query={quote_plus(term)}"
            resp = _safe_request(search_url)
            if resp:
                soup = BeautifulSoup(resp.text, "html.parser")
                for a_tag in soup.select("article a[href], .list_content a[href], .media_rows a[href]")[:max_results]:
                    link = a_tag.get("href", "")
                    if not link.startswith("http"):
                        link = f"https://www.cnbcindonesia.com{link}"
                    title = a_tag.get_text(strip=True) or ""
                    if title and link:
                        pub_date = _extract_date_from_url(link)
                        if not pub_date:
                            pub_date = _extract_date_from_element(a_tag.parent)
                        articles.append({
                            "ticker": ticker,
                            "title": title,
                            "source_url": link,
                            "source_domain": "cnbcindonesia.com",
                            "source_tier": 2,
                            "published_at": pub_date,
                            "content": None,
                            "is_macro": False,
                        })
            time.sleep(SCRAPE_REQUEST_DELAY)
        except Exception as e:
            logger.warning(f"CNBC Indonesia scrape failed for '{term}': {e}")

    # Kontan
    try:
        search_url = f"https://www.kontan.co.id/search/?search={quote_plus(clean_ticker)}"
        resp = _safe_request(search_url)
        if resp:
            soup = BeautifulSoup(resp.text, "html.parser")
            for a_tag in soup.select(".list-berita a[href], .isi a[href]")[:max_results]:
                link = a_tag.get("href", "")
                if not link.startswith("http"):
                    link = f"https://www.kontan.co.id{link}"
                title = a_tag.get_text(strip=True) or ""
                if title and link and len(title) > 10:
                    pub_date = _extract_date_from_url(link)
                    if not pub_date:
                        pub_date = _extract_date_from_element(a_tag.parent)
                    articles.append({
                        "ticker": ticker,
                        "title": title,
                        "source_url": link,
                        "source_domain": "kontan.co.id",
                        "source_tier": 2,
                        "published_at": pub_date,
                        "content": None,
                        "is_macro": False,
                    })
        time.sleep(SCRAPE_REQUEST_DELAY)
    except Exception as e:
        logger.warning(f"Kontan scrape failed: {e}")

    logger.info(f"Found {len(articles)} articles from IHSG sources for {ticker}")
    return articles


# ---------------------------------------------------------------------------
# Macro / Sector News Scraping
# ---------------------------------------------------------------------------
def scrape_macro_news(
    ticker: str,
    profile: dict,
    max_results: int = SCRAPE_MAX_ARTICLES_PER_SOURCE,
) -> list[dict]:
    """
    Scrape sector/commodity macro news using the ticker profile's related_keywords.
    E.g., for ENRG (oil company), this scrapes "oil price", "crude oil", "OPEC" news.
    These articles are tagged with is_macro=True for different weighting.
    """
    keywords = profile.get("related_keywords", [])
    if not keywords:
        return []

    country = profile.get("country", "US")
    articles = []

    # Pick top 3 keywords to avoid too many requests
    for keyword in keywords[:3]:
        try:
            query = quote_plus(keyword)
            if country == "ID":
                rss_url = f"https://news.google.com/rss/search?q={query}&hl=id&gl=ID&ceid=ID:id"
            else:
                rss_url = f"https://news.google.com/rss/search?q={query}&hl=en&gl=US&ceid=US:en"

            feed = feedparser.parse(rss_url, request_headers=_get_headers())

            for entry in feed.entries[:max_results // 2]:  # Half the limit for macro
                source_url = entry.get("link", "")
                title = entry.get("title", "")
                published = entry.get("published", "")

                pub_date = None
                if published:
                    try:
                        pub_struct = entry.get("published_parsed")
                        if pub_struct:
                            pub_date = datetime(*pub_struct[:6]).isoformat()
                    except Exception:
                        pub_date = published

                domain = extract_domain(source_url)
                source_info = get_source_info(domain)

                articles.append({
                    "ticker": ticker,
                    "title": title,
                    "source_url": source_url,
                    "source_domain": domain,
                    "source_tier": source_info["tier"],
                    "published_at": pub_date,
                    "content": None,
                    "is_macro": True,
                })

            time.sleep(SCRAPE_REQUEST_DELAY)
        except Exception as e:
            logger.warning(f"Macro news scrape failed for '{keyword}': {e}")

    logger.info(f"Found {len(articles)} macro/sector articles for {ticker}")
    return articles


# ---------------------------------------------------------------------------
# Article Content Extraction
# ---------------------------------------------------------------------------
def extract_article_content(url: str) -> str | None:
    """
    Extract main article text from a URL using trafilatura.
    Falls back to BeautifulSoup if trafilatura fails.
    """
    try:
        import trafilatura
        downloaded = trafilatura.fetch_url(url)
        if downloaded:
            text = trafilatura.extract(downloaded)
            if text and len(text) > 50:
                return text
    except ImportError:
        logger.debug("trafilatura not available, using BeautifulSoup fallback")
    except Exception as e:
        logger.debug(f"trafilatura failed for {url}: {e}")

    # Fallback: BeautifulSoup
    try:
        resp = _safe_request(url)
        if resp:
            soup = BeautifulSoup(resp.text, "html.parser")
            # Remove noise
            for tag in soup(["script", "style", "nav", "header", "footer", "aside"]):
                tag.decompose()
            # Try article body
            body = soup.find("article") or soup.find("main") or soup.find("body")
            if body:
                paragraphs = body.find_all("p")
                text = " ".join(p.get_text(strip=True) for p in paragraphs)
                if len(text) > 50:
                    return text[:5000]
    except Exception as e:
        logger.debug(f"BS4 fallback failed for {url}: {e}")

    return None


# ---------------------------------------------------------------------------
# Twitter/X Scraping (basic search scraping)
# ---------------------------------------------------------------------------
def scrape_twitter(ticker: str, max_results: int = SCRAPE_MAX_ARTICLES_PER_SOURCE) -> list[dict]:
    """
    Search recent tweets about a ticker.
    Uses Nitter instances or direct search scraping as a fallback.
    Note: For production, consider using the X API with proper auth.
    """
    clean_ticker = ticker.replace("$", "")
    articles = []

    # Try Nitter instances
    nitter_instances = [
        "https://nitter.privacydev.net",
        "https://nitter.poast.org",
    ]

    for instance in nitter_instances:
        try:
            search_url = f"{instance}/search?f=tweets&q=%24{clean_ticker}"
            resp = _safe_request(search_url, timeout=10)
            if resp:
                soup = BeautifulSoup(resp.text, "html.parser")
                for tweet in soup.select(".timeline-item, .tweet-body")[:max_results]:
                    content = tweet.get_text(strip=True)
                    link_tag = tweet.find("a", class_="tweet-link")
                    link = ""
                    if link_tag:
                        link = f"{instance}{link_tag.get('href', '')}"

                    if content and len(content) > 10:
                        articles.append({
                            "ticker": ticker,
                            "title": content[:200],
                            "source_url": link or f"{instance}/search?q={clean_ticker}",
                            "source_domain": "x.com",
                            "source_tier": 3,
                            "published_at": None,
                            "content": content,
                            "is_macro": False,
                        })

                if articles:
                    break  # Got results from this instance
            time.sleep(SCRAPE_REQUEST_DELAY)
        except Exception as e:
            logger.debug(f"Nitter instance {instance} failed: {e}")
            continue

    logger.info(f"Found {len(articles)} tweets for {ticker}")
    return articles


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------
def search_and_scrape(
    ticker: str,
    profile: dict | None = None,
    fetch_content: bool = True,
    date_range: str | None = None,
) -> list[dict]:
    """
    Full scraping pipeline for a single ticker.
    Uses ticker profile for locale-aware scraping and relevance filtering.
    Aggregates from all sources, deduplicates by URL.
    Filters articles by date_range (this_month / 1_month / 3_months).
    """
    if date_range is None:
        cfg = get_config()
        date_range = cfg.get("scrape_date_range", SCRAPE_DATE_RANGE)
    all_articles = []
    seen_urls = set()

    country = (profile or {}).get("country", "")
    exchange = (profile or {}).get("exchange", "")

    # 1. Google News RSS (locale-aware)
    try:
        articles = scrape_google_news_rss(ticker, profile=profile, date_range=date_range)
        all_articles.extend(articles)
    except Exception as e:
        logger.error(f"Google News RSS failed for {ticker}: {e}")
    time.sleep(SCRAPE_REQUEST_DELAY)

    # 2. Yahoo Finance RSS (exchange-aware)
    try:
        articles = scrape_yahoo_finance_rss(ticker, profile=profile)
        all_articles.extend(articles)
    except Exception as e:
        logger.error(f"Yahoo Finance RSS failed for {ticker}: {e}")
    time.sleep(SCRAPE_REQUEST_DELAY)

    # 3. IHSG Sources (for Indonesian tickers)
    if country == "ID" or exchange == "JCI":
        try:
            articles = scrape_ihsg_sources(ticker, profile=profile)
            all_articles.extend(articles)
        except Exception as e:
            logger.error(f"IHSG sources failed for {ticker}: {e}")
        time.sleep(SCRAPE_REQUEST_DELAY)

    # 4. Macro/Sector News (if profile has related keywords)
    if profile and profile.get("related_keywords"):
        try:
            articles = scrape_macro_news(ticker, profile)
            all_articles.extend(articles)
        except Exception as e:
            logger.error(f"Macro news scrape failed for {ticker}: {e}")
        time.sleep(SCRAPE_REQUEST_DELAY)

    # 5. Twitter/X
    try:
        articles = scrape_twitter(ticker)
        all_articles.extend(articles)
    except Exception as e:
        logger.error(f"Twitter scrape failed for {ticker}: {e}")

    # --- Relevance Filter ---
    # For non-macro articles, check if the title mentions the ticker/company
    filtered_articles = []
    filtered_count = 0
    for article in all_articles:
        if article.get("is_macro"):
            # Macro articles are always relevant (they're sector-level news)
            filtered_articles.append(article)
        elif _is_relevant_article(ticker, article.get("title", ""), profile):
            filtered_articles.append(article)
        else:
            filtered_count += 1

    if filtered_count > 0:
        logger.info(f"Filtered out {filtered_count} irrelevant articles for {ticker}")

    # Deduplicate by URL
    unique_articles = []
    for article in filtered_articles:
        url = article.get("source_url", "")
        if url and url not in seen_urls:
            seen_urls.add(url)
            unique_articles.append(article)

    # --- Date Range Filter ---
    unique_articles = _filter_by_date(unique_articles, date_range)

    # Sort by freshness — newest first
    unique_articles.sort(
        key=lambda a: a.get("published_at") or "1970-01-01",
        reverse=True,
    )

    # Optionally fetch full content for articles that don't have it
    if fetch_content:
        for article in unique_articles:
            if not article.get("content") and article.get("source_url"):
                time.sleep(SCRAPE_REQUEST_DELAY * 0.5)
                content = extract_article_content(article["source_url"])
                if content:
                    article["content"] = content

    logger.info(f"Total unique articles for {ticker}: {len(unique_articles)}")
    return unique_articles
