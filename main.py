"""
StockMood - CLI Entry Point / Pipeline Orchestrator
Runs the full scrape → analyze → aggregate pipeline.
"""

import argparse
import json
import logging
import sys
from datetime import datetime

from config import get_config
from database import (
    get_db,
    insert_article,
    insert_pipeline_run,
    insert_sentiment,
    insert_snapshot,
    get_sentiments_for_ticker,
    get_unanalyzed_articles,
    update_pipeline_run,
)
from scraper import search_and_scrape
from sentiment import get_sentiment_engine, SENTIMENT_NUMERIC
from credibility import compute_dynamic_weight, compute_weighted_score
from aggregator import aggregate_ticker_sentiment
from bridge import should_use_external_llm, analyze_with_external_llm, should_recheck_neutral
from ticker_profile import get_or_create_profile

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("stockmood")


def run_pipeline(tickers: list[str] | None = None, fetch_content: bool = True) -> dict:
    """
    Full pipeline:
      1. Load watchlist
      2. For each ticker → scrape articles → insert into DB
      3. For each unanalyzed article → FinBERT → if low confidence → external LLM
      4. Compute weighted scores → aggregate → save snapshots
      5. Return summary

    Returns:
        {
            "tickers": [...],
            "results": { "AAPL": {...}, "TSLA": {...} },
            "total_articles": int,
            "total_analyzed": int,
            "errors": [...]
        }
    """
    cfg = get_config()
    if tickers is None:
        tickers = cfg.get("watchlist", ["AAPL"])

    logger.info(f"🚀 Starting pipeline for: {', '.join(tickers)}")

    errors = []
    total_articles = 0
    total_analyzed = 0
    results = {}

    with get_db() as conn:
        # Log pipeline run
        run_id = insert_pipeline_run(conn, tickers)
        conn.commit()

        # Load FinBERT
        try:
            sentiment_engine = get_sentiment_engine()
        except Exception as e:
            logger.error(f"❌ Failed to load FinBERT: {e}")
            errors.append(f"FinBERT load failed: {e}")
            update_pipeline_run(conn, run_id, errors=errors, status="failed")
            conn.commit()
            return {"tickers": tickers, "results": {}, "total_articles": 0, "total_analyzed": 0, "errors": errors}

        for ticker in tickers:
            logger.info(f"━━━ Processing: {ticker} ━━━")

            # ── Step 0: Load/Generate Ticker Profile ──
            profile = get_or_create_profile(ticker, conn=conn)
            if profile:
                logger.info(
                    f"📋 Profile: {profile['company_name']} "
                    f"({profile['exchange']}, {profile['country']}) "
                    f"sector={profile['sector']}"
                )
            else:
                logger.warning(f"⚠️ No profile available for {ticker} — using basic scraping")

            # ── Step 1: Scrape ──
            try:
                articles = search_and_scrape(ticker, profile=profile, fetch_content=fetch_content)
                logger.info(f"📰 Scraped {len(articles)} articles for {ticker}")
            except Exception as e:
                logger.error(f"Scrape failed for {ticker}: {e}")
                errors.append(f"Scrape {ticker}: {e}")
                articles = []

            # Insert into DB
            inserted = 0
            for article in articles:
                aid = insert_article(
                    conn,
                    ticker=article["ticker"],
                    source_url=article["source_url"],
                    source_domain=article["source_domain"],
                    source_tier=article["source_tier"],
                    title=article.get("title"),
                    content=article.get("content"),
                    published_at=article.get("published_at"),
                )
                if aid is not None:
                    inserted += 1
            conn.commit()
            total_articles += inserted
            logger.info(f"💾 Inserted {inserted} new articles (skipped {len(articles) - inserted} duplicates)")

            # ── Step 2: Analyze Unanalyzed Articles ──
            unanalyzed = get_unanalyzed_articles(conn, ticker)
            logger.info(f"🔍 Analyzing {len(unanalyzed)} unanalyzed articles for {ticker}")

            # Get past sentiments for consistency bonus
            past_sentiments = get_sentiments_for_ticker(conn, ticker)

            for article in unanalyzed:
                text = article.get("content") or article.get("title") or ""
                if not text.strip():
                    continue

                # Run FinBERT
                try:
                    local_result = sentiment_engine.analyze(text)
                except Exception as e:
                    logger.warning(f"FinBERT error on article {article['id']}: {e}")
                    errors.append(f"FinBERT article {article['id']}: {e}")
                    continue

                sentiment_label = local_result["sentiment_label"]
                confidence = local_result["confidence"]
                method = "local_finbert"

                # ── Step 3: Hybrid Bridge ──
                use_llm = should_use_external_llm(confidence)
                recheck = should_recheck_neutral(local_result)

                if use_llm or recheck:
                    reason = "low confidence" if use_llm else "suspicious neutral"
                    logger.info(f"  🌐 {reason} (conf={confidence:.2f}) → routing to external LLM")
                    ext_result = analyze_with_external_llm(ticker, text)
                    if ext_result["confidence"] > 0:
                        sentiment_label = ext_result["sentiment_label"]
                        confidence = ext_result["confidence"]
                        method = ext_result["method"]

                # ── Step 4: Compute Weighted Score ──
                dynamic_weight, weight_details = compute_dynamic_weight(
                    url=article["source_url"],
                    published_at=article.get("published_at"),
                    engagement=None,  # TODO: pass engagement for social sources
                    ticker=ticker,
                    current_sentiment=sentiment_label,
                    past_sentiments=past_sentiments,
                )

                weighted_score = compute_weighted_score(sentiment_label, confidence, dynamic_weight)

                # Save to DB
                insert_sentiment(
                    conn,
                    article_id=article["id"],
                    sentiment_label=sentiment_label,
                    confidence=confidence,
                    source_weight=dynamic_weight,
                    weighted_score=weighted_score,
                    method=method,
                    raw_scores=local_result.get("raw_scores"),
                )
                total_analyzed += 1

                label_icon = {"bullish": "🟢", "bearish": "🔴", "neutral": "🟡"}
                logger.info(
                    f"  {label_icon.get(sentiment_label, '⚪')} {sentiment_label.upper()} "
                    f"(conf={confidence:.2f}, weight={dynamic_weight:.2f}, wscore={weighted_score:+.4f}) "
                    f"[{method}] — {article.get('title', '')[:60]}"
                )

            conn.commit()

            # ── Step 5: Aggregate ──
            all_sentiments = get_sentiments_for_ticker(conn, ticker)
            agg = aggregate_ticker_sentiment(all_sentiments)

            insert_snapshot(
                conn,
                ticker=ticker,
                final_sentiment=agg["final_sentiment"],
                final_score=agg["final_score"],
                article_count=agg["article_count"],
                bull_count=agg["bull_count"],
                bear_count=agg["bear_count"],
                neutral_count=agg["neutral_count"],
            )
            conn.commit()

            results[ticker] = agg
            sentiment_icon = {"bullish": "🟢", "bearish": "🔴", "neutral": "🟡"}
            logger.info(
                f"📊 {ticker}: {sentiment_icon.get(agg['final_sentiment'], '⚪')} "
                f"{agg['final_sentiment'].upper()} ({agg['details']})"
            )

        # Update pipeline run log
        update_pipeline_run(
            conn,
            run_id,
            articles_found=total_articles,
            articles_analyzed=total_analyzed,
            errors=errors if errors else None,
            status="completed",
        )
        conn.commit()

    logger.info(f"✅ Pipeline complete. {total_articles} articles scraped, {total_analyzed} analyzed.")

    return {
        "tickers": tickers,
        "results": results,
        "total_articles": total_articles,
        "total_analyzed": total_analyzed,
        "errors": errors,
    }


def print_summary(result: dict) -> None:
    """Pretty-print the pipeline results."""
    print("\n" + "=" * 60)
    print("  📈 STOCKMOOD — Sentiment Summary")
    print("=" * 60)

    for ticker, agg in result.get("results", {}).items():
        icon = {"bullish": "🟢", "bearish": "🔴", "neutral": "🟡"}
        sentiment = agg["final_sentiment"]
        print(f"\n  {icon.get(sentiment, '⚪')} {ticker:8s}  {sentiment.upper():8s}  "
              f"score={agg['final_score']:+.4f}  "
              f"({agg['bull_count']}↑ {agg['bear_count']}↓ {agg['neutral_count']}→)")

    print(f"\n  📰 Total: {result['total_articles']} articles scraped, "
          f"{result['total_analyzed']} analyzed")

    if result.get("errors"):
        print(f"  ⚠️  {len(result['errors'])} errors occurred")

    print("=" * 60 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="StockMood — Hybrid Local-First Stock Sentiment Crawler",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                          # Use default watchlist
  python main.py --tickers AAPL TSLA      # Specific tickers
  python main.py --tickers BBCA BMRI      # IHSG tickers
  python main.py --no-content             # Skip full article extraction
        """,
    )
    parser.add_argument(
        "--tickers", "-t",
        nargs="+",
        help="Tickers to analyze (overrides watchlist config)",
    )
    parser.add_argument(
        "--no-content",
        action="store_true",
        help="Skip fetching full article content (faster, uses titles only)",
    )

    args = parser.parse_args()
    result = run_pipeline(tickers=args.tickers, fetch_content=not args.no_content)
    print_summary(result)


if __name__ == "__main__":
    main()
