"""
StockMood - Streamlit Dashboard
Web GUI with Dashboard, Activity Log, and Settings tabs.
"""

import json
import sys
import subprocess
from datetime import datetime

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from config import (
    DEFAULT_WATCHLIST,
    SOURCE_REGISTRY,
    TIER_BASE_WEIGHTS,
    LOCAL_CONFIDENCE_THRESHOLD,
    LLM_PROVIDER,
    GEMINI_MODEL,
    OPENAI_MODEL,
    OLLAMA_MODEL,
    BULLISH_THRESHOLD,
    BEARISH_THRESHOLD,
    SCRAPE_DATE_RANGE,
    SCRAPE_DATE_RANGE_OPTIONS,
    get_config,
    save_user_config,
    load_user_config,
)
from database import (
    get_db,
    get_latest_snapshots,
    get_all_sentiments,
    get_pipeline_runs,
    get_snapshot_history,
    get_sentiments_for_ticker,
    get_all_ticker_profiles,
)


# ---------------------------------------------------------------------------
# Page Config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="StockMood — Sentiment Crawler",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Premium CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* ── Global ── */
    .stApp {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
        border-right: 1px solid rgba(148, 163, 184, 0.08);
    }
    section[data-testid="stSidebar"] .stMarkdown p,
    section[data-testid="stSidebar"] .stMarkdown li {
        color: #cbd5e1;
    }
    section[data-testid="stSidebar"] h1 {
        background: linear-gradient(135deg, #38bdf8, #818cf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        letter-spacing: -0.02em;
    }

    /* ── Tabs ── */
    div[data-testid="stTabs"] button {
        font-size: 1em;
        font-weight: 600;
        letter-spacing: 0.01em;
        padding: 0.7rem 1.2rem;
        border-radius: 8px 8px 0 0;
    }
    div[data-testid="stTabs"] button[aria-selected="true"] {
        border-bottom: 3px solid #818cf8;
    }

    /* ── Sentiment Cards ── */
    .sm-card {
        border-radius: 14px;
        padding: 24px 20px;
        text-align: center;
        backdrop-filter: blur(16px);
        border: 1px solid rgba(255,255,255,0.06);
        transition: transform 0.25s cubic-bezier(.4,0,.2,1), box-shadow 0.25s ease;
        margin-bottom: 8px;
    }
    .sm-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 8px 30px rgba(0,0,0,0.25);
    }
    .sm-card.bullish {
        background: linear-gradient(135deg, rgba(16,185,129,0.18) 0%, rgba(16,185,129,0.04) 100%);
        border-color: rgba(16,185,129,0.25);
    }
    .sm-card.bearish {
        background: linear-gradient(135deg, rgba(239,68,68,0.18) 0%, rgba(239,68,68,0.04) 100%);
        border-color: rgba(239,68,68,0.25);
    }
    .sm-card.neutral {
        background: linear-gradient(135deg, rgba(250,204,21,0.14) 0%, rgba(250,204,21,0.03) 100%);
        border-color: rgba(250,204,21,0.20);
    }
    .sm-ticker {
        font-size: 1.6em;
        font-weight: 800;
        letter-spacing: -0.03em;
        margin-bottom: 2px;
    }
    .sm-label {
        font-size: 0.85em;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 2px;
        margin-bottom: 6px;
    }
    .sm-score {
        font-size: 2.2em;
        font-weight: 300;
        letter-spacing: -0.02em;
        line-height: 1.1;
        margin: 6px 0 8px;
    }
    .sm-meta {
        font-size: 0.78em;
        opacity: 0.55;
        letter-spacing: 0.02em;
    }
    .sm-bar {
        display: flex;
        gap: 3px;
        justify-content: center;
        margin-top: 10px;
        height: 4px;
    }
    .sm-bar span {
        border-radius: 2px;
        flex: 1;
        max-width: 40px;
    }

    /* ── Section Headers ── */
    .section-header {
        font-size: 0.75em;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 2.5px;
        color: #64748b;
        margin: 8px 0 12px;
        padding-bottom: 8px;
        border-bottom: 1px solid rgba(148,163,184,0.1);
    }

    /* ── Metric Cards (override) ── */
    div[data-testid="stMetric"] {
        background: rgba(30, 41, 59, 0.5);
        border: 1px solid rgba(148, 163, 184, 0.08);
        border-radius: 10px;
        padding: 16px;
    }
    div[data-testid="stMetric"] label {
        font-size: 0.72em !important;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        color: #94a3b8 !important;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        font-weight: 700;
        font-size: 1.6em;
    }

    /* ── Empty state ── */
    .empty-state {
        text-align: center;
        padding: 60px 20px;
        opacity: 0.6;
    }
    .empty-state .icon { font-size: 3em; margin-bottom: 12px; }
    .empty-state .msg { font-size: 1.05em; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
_COLORS = {"bullish": "#10b981", "bearish": "#ef4444", "neutral": "#facc15"}
_ICONS = {"bullish": "▲", "bearish": "▼", "neutral": "●"}


def sentiment_color(label: str) -> str:
    return _COLORS.get(label, "#64748b")


def render_ticker_card(
    ticker: str, sentiment: str, score: float,
    article_count: int, bull: int, bear: int, neutral: int,
):
    color = sentiment_color(sentiment)
    icon = _ICONS.get(sentiment, "●")
    total = max(bull + bear + neutral, 1)

    # Proportional bar segments
    bw = round(bull / total * 100)
    ew = round(bear / total * 100)
    nw = 100 - bw - ew

    st.markdown(f"""
    <div class="sm-card {sentiment}">
        <div class="sm-ticker">{ticker}</div>
        <div class="sm-label" style="color:{color};">{icon} {sentiment}</div>
        <div class="sm-score" style="color:{color};">{score:+.3f}</div>
        <div class="sm-meta">{article_count} articles &nbsp;·&nbsp; {bull}↑ {bear}↓ {neutral}→</div>
        <div class="sm-bar">
            <span style="background:#10b981;width:{bw}%"></span>
            <span style="background:#ef4444;width:{ew}%"></span>
            <span style="background:#facc15;width:{nw}%"></span>
        </div>
    </div>
    """, unsafe_allow_html=True)


def section_header(text: str):
    st.markdown(f'<div class="section-header">{text}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Chart theme
# ---------------------------------------------------------------------------
_CHART_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, sans-serif", size=12, color="#94a3b8"),
    margin=dict(l=16, r=16, t=8, b=16),
    xaxis=dict(gridcolor="rgba(148,163,184,0.06)"),
    yaxis=dict(gridcolor="rgba(148,163,184,0.06)"),
)


# ---------------------------------------------------------------------------
# Pipeline runner with live progress
# ---------------------------------------------------------------------------
def _run_pipeline_with_progress(tickers: list[str], fetch_content: bool = True, date_range: str | None = None):
    from database import (
        get_db as _get_db,
        insert_article,
        insert_pipeline_run,
        insert_sentiment,
        insert_snapshot,
        get_sentiments_for_ticker as _get_sents,
        get_unanalyzed_articles,
        update_pipeline_run,
    )
    from scraper import search_and_scrape
    from credibility import compute_dynamic_weight, compute_weighted_score
    from aggregator import aggregate_ticker_sentiment
    from bridge import should_use_external_llm, analyze_with_external_llm

    errors: list[str] = []
    total_articles = 0
    total_analyzed = 0
    results: dict = {}

    progress_bar = st.progress(0, text="Initializing…")
    status_container = st.status("Pipeline running…", expanded=True)

    with _get_db() as conn:
        run_id = insert_pipeline_run(conn, tickers)
        conn.commit()

        with status_container:
            st.write("⏳ Loading FinBERT model…")
        try:
            from sentiment import get_sentiment_engine
            sentiment_engine = get_sentiment_engine()
            with status_container:
                st.write("✅ FinBERT loaded")
        except Exception as e:
            with status_container:
                st.error(f"Failed to load FinBERT: {e}")
            errors.append(f"FinBERT load failed: {e}")
            update_pipeline_run(conn, run_id, errors=errors, status="failed")
            conn.commit()
            progress_bar.progress(1.0, text="Failed")
            return {"tickers": tickers, "results": {}, "total_articles": 0, "total_analyzed": 0, "errors": errors}

        for idx, ticker in enumerate(tickers):
            progress_bar.progress(idx / len(tickers), text=f"Processing {ticker}…")
            with status_container:
                st.write(f"**── {ticker} ──**")

            # Load/generate ticker profile
            with status_container:
                st.write(f"  Loading ticker profile…")
            try:
                from ticker_profile import get_or_create_profile
                profile = get_or_create_profile(ticker, conn=conn)
                if profile:
                    with status_container:
                        st.write(f"  📋 {profile.get('company_name', ticker)} ({profile.get('exchange', '?')}, {profile.get('country', '?')})")
                else:
                    profile = None
            except Exception as e:
                with status_container:
                    st.write(f"  ⚠ Profile error: {e}")
                profile = None

            # Scrape
            with status_container:
                st.write(f"  Scraping articles…")
            try:
                articles = search_and_scrape(ticker, profile=profile, fetch_content=fetch_content, date_range=date_range)
                with status_container:
                    st.write(f"  Found {len(articles)} articles")
            except Exception as e:
                with status_container:
                    st.write(f"  ⚠ Scrape error: {e}")
                errors.append(f"Scrape {ticker}: {e}")
                articles = []

            inserted = 0
            for article in articles:
                aid = insert_article(
                    conn, ticker=article["ticker"], source_url=article["source_url"],
                    source_domain=article["source_domain"], source_tier=article["source_tier"],
                    title=article.get("title"), content=article.get("content"),
                    published_at=article.get("published_at"),
                )
                if aid is not None:
                    inserted += 1
            conn.commit()
            total_articles += inserted
            with status_container:
                st.write(f"  💾 {inserted} new · {len(articles) - inserted} duplicates")

            # Analyze
            unanalyzed = get_unanalyzed_articles(conn, ticker)
            with status_container:
                st.write(f"  Analyzing {len(unanalyzed)} articles…")
            past_sentiments = _get_sents(conn, ticker)

            for article in unanalyzed:
                text = article.get("content") or article.get("title") or ""
                if not text.strip():
                    continue
                try:
                    local_result = sentiment_engine.analyze(text)
                except Exception as e:
                    errors.append(f"FinBERT article {article['id']}: {e}")
                    continue

                sentiment_label = local_result["sentiment_label"]
                confidence = local_result["confidence"]
                method = "local_finbert"

                if should_use_external_llm(confidence):
                    with status_container:
                        st.write(f"    → External LLM (conf={confidence:.2f})")
                    ext_result = analyze_with_external_llm(ticker, text)
                    if ext_result["confidence"] > 0:
                        sentiment_label, confidence, method = (
                            ext_result["sentiment_label"], ext_result["confidence"], ext_result["method"]
                        )

                dynamic_weight, _ = compute_dynamic_weight(
                    url=article["source_url"], published_at=article.get("published_at"),
                    ticker=ticker, current_sentiment=sentiment_label, past_sentiments=past_sentiments,
                )
                weighted_score = compute_weighted_score(sentiment_label, confidence, dynamic_weight)
                insert_sentiment(
                    conn, article_id=article["id"], sentiment_label=sentiment_label,
                    confidence=confidence, source_weight=dynamic_weight,
                    weighted_score=weighted_score, method=method, raw_scores=local_result.get("raw_scores"),
                )
                total_analyzed += 1

                icon = _ICONS.get(sentiment_label, "●")
                with status_container:
                    st.write(f"    {icon} {sentiment_label} ({confidence:.2f}) — {(article.get('title') or '')[:55]}")

            conn.commit()

            # Aggregate
            all_sentiments = _get_sents(conn, ticker)
            agg = aggregate_ticker_sentiment(all_sentiments)
            insert_snapshot(
                conn, ticker=ticker, final_sentiment=agg["final_sentiment"],
                final_score=agg["final_score"], article_count=agg["article_count"],
                bull_count=agg["bull_count"], bear_count=agg["bear_count"], neutral_count=agg["neutral_count"],
            )
            conn.commit()
            results[ticker] = agg
            icon = _ICONS.get(agg["final_sentiment"], "●")
            with status_container:
                st.write(f"  **{icon} {agg['final_sentiment'].upper()}** · {agg['details']}")

        update_pipeline_run(
            conn, run_id, articles_found=total_articles,
            articles_analyzed=total_analyzed, errors=errors if errors else None, status="completed",
        )
        conn.commit()

    progress_bar.progress(1.0, text="Complete")
    status_container.update(label="✅ Pipeline complete", state="complete", expanded=False)

    return {
        "tickers": tickers, "results": results,
        "total_articles": total_articles, "total_analyzed": total_analyzed, "errors": errors,
    }


# ---------------------------------------------------------------------------
# Tab: Dashboard
# ---------------------------------------------------------------------------
def render_dashboard():

    # ── Pipeline Controls ──
    with st.container(border=True):
        cfg = get_config()
        current_watchlist = cfg.get("watchlist", DEFAULT_WATCHLIST)

        c1, c2, c3, c4 = st.columns([4, 1, 1, 1])
        with c1:
            ticker_input = st.text_input(
                "Tickers",
                value=", ".join(current_watchlist),
                placeholder="AAPL, TSLA, $SPX, BBCA",
                label_visibility="collapsed",
            )
        with c2:
            # Date range selector
            current_range = cfg.get("scrape_date_range", SCRAPE_DATE_RANGE)
            range_keys = list(SCRAPE_DATE_RANGE_OPTIONS.keys())
            range_labels = list(SCRAPE_DATE_RANGE_OPTIONS.values())
            range_idx = range_keys.index(current_range) if current_range in range_keys else 1
            selected_range_label = st.selectbox(
                "Date Range",
                range_labels,
                index=range_idx,
                label_visibility="collapsed",
                help="Filter articles by publication date",
            )
            selected_range = range_keys[range_labels.index(selected_range_label)]
        with c3:
            fetch_content = st.toggle("Full content", value=True, help="Fetch full articles (slower but better accuracy)")
        with c4:
            tickers = [t.strip().upper() for t in ticker_input.split(",") if t.strip()]
            run_clicked = st.button(
                "▶  Run", type="primary", disabled=not tickers, width="stretch",
            )

        if run_clicked:
            result = _run_pipeline_with_progress(tickers, fetch_content=fetch_content, date_range=selected_range)
            st.session_state["last_run"] = result

    # ── Last run metrics ──
    if "last_run" in st.session_state:
        r = st.session_state["last_run"]
        err_count = len(r.get("errors", []))
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Tickers", len(r.get("tickers", [])))
        m2.metric("Articles Scraped", r["total_articles"])
        m3.metric("Analyzed", r["total_analyzed"])
        m4.metric("Errors", err_count, delta=f"{err_count}" if err_count else None, delta_color="inverse")

    # ── Ticker sentiment cards ──
    with get_db() as conn:
        snapshots = get_latest_snapshots(conn)

    if not snapshots:
        st.markdown(
            '<div class="empty-state">'
            '<div class="icon">📡</div>'
            '<div class="msg">No data yet — enter tickers above and click <b>Run</b></div>'
            '</div>',
            unsafe_allow_html=True,
        )
        return

    section_header("Current Sentiment")
    cols = st.columns(min(len(snapshots), 4))
    for i, snap in enumerate(snapshots):
        with cols[i % len(cols)]:
            render_ticker_card(
                ticker=snap["ticker"], sentiment=snap["final_sentiment"],
                score=snap["final_score"], article_count=snap["article_count"],
                bull=snap["bull_count"], bear=snap["bear_count"], neutral=snap["neutral_count"],
            )

    # ── Charts ──
    section_header("Analytics")
    chart_left, chart_right = st.columns(2)

    with chart_left:
        st.caption("SENTIMENT HISTORY")
        selected_ticker = st.selectbox(
            "Ticker", [s["ticker"] for s in snapshots], key="hist_ticker", label_visibility="collapsed",
        )
        if selected_ticker:
            with get_db() as conn:
                history = get_snapshot_history(conn, selected_ticker, limit=30)
            if history:
                df_h = pd.DataFrame(history)
                df_h["time"] = pd.to_datetime(df_h["snapshot_at"])
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=df_h["time"], y=df_h["final_score"], mode="lines+markers",
                    line=dict(width=2.5, color="#818cf8"),
                    marker=dict(size=7, color=[sentiment_color(s) for s in df_h["final_sentiment"]],
                                line=dict(width=1, color="rgba(0,0,0,0.3)")),
                    hovertemplate="Score: %{y:+.3f}<br>%{x|%b %d, %H:%M}<extra></extra>",
                    fill="tozeroy", fillcolor="rgba(129,140,248,0.06)",
                ))
                fig.update_layout(**_CHART_LAYOUT, height=320, yaxis_title="Score")
                fig.add_hline(y=0, line_dash="dot", line_color="rgba(148,163,184,0.15)")
                st.plotly_chart(fig, width="stretch")
            else:
                st.caption("No history yet.")

    with chart_right:
        st.caption("SOURCE DISTRIBUTION")
        with get_db() as conn:
            all_sents = get_all_sentiments(conn, limit=500)
        if all_sents:
            df_s = pd.DataFrame(all_sents)
            tier_map = {1: "Tier 1 · Finance", 2: "Tier 2 · General", 3: "Tier 3 · Social"}
            df_s["tier_label"] = df_s["source_tier"].map(tier_map).fillna("Unknown")
            tier_counts = df_s["tier_label"].value_counts()
            fig2 = px.pie(
                values=tier_counts.values, names=tier_counts.index,
                color_discrete_sequence=["#10b981", "#3b82f6", "#facc15", "#64748b"],
                hole=0.55,
            )
            fig2.update_traces(textposition="inside", textinfo="percent+label",
                               textfont_size=11, textfont_color="white")
            fig2.update_layout(**_CHART_LAYOUT, height=320, showlegend=False)
            st.plotly_chart(fig2, width="stretch")
        else:
            st.caption("No data yet.")

    # ── Articles Table ──
    section_header("Recent Articles")
    with get_db() as conn:
        all_sents = get_all_sentiments(conn, limit=100)
    if all_sents:
        df = pd.DataFrame(all_sents)
        display_cols = ["ticker", "title", "sentiment_label", "confidence", "source_domain", "source_tier", "weighted_score", "method"]
        available_cols = [c for c in display_cols if c in df.columns]
        st.dataframe(
            df[available_cols], width="stretch", height=400,
            column_config={
                "ticker": st.column_config.TextColumn("Ticker", width="small"),
                "title": st.column_config.TextColumn("Title"),
                "sentiment_label": st.column_config.TextColumn("Sentiment", width="small"),
                "confidence": st.column_config.ProgressColumn("Confidence", min_value=0, max_value=1, format="%.2f"),
                "source_domain": st.column_config.TextColumn("Source"),
                "weighted_score": st.column_config.NumberColumn("W.Score", format="%+.3f"),
                "source_tier": st.column_config.NumberColumn("Tier", width="small"),
                "method": st.column_config.TextColumn("Method", width="small"),
            },
        )


# ---------------------------------------------------------------------------
# Tab: Activity Log
# ---------------------------------------------------------------------------
def render_activity_log():

    with get_db() as conn:
        runs = get_pipeline_runs(conn, limit=50)

    if not runs:
        st.markdown(
            '<div class="empty-state">'
            '<div class="icon">📋</div>'
            '<div class="msg">No pipeline runs recorded yet</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        return

    # Run History
    section_header("Pipeline Run History")
    for run in runs:
        started = run.get("started_at", "")
        finished = run.get("finished_at", "")
        status = run.get("status", "unknown")
        tickers = json.loads(run.get("tickers", "[]")) if isinstance(run.get("tickers"), str) else run.get("tickers", [])
        articles_found = run.get("articles_found", 0)
        articles_analyzed = run.get("articles_analyzed", 0)
        errors_raw = run.get("errors")
        errors = json.loads(errors_raw) if errors_raw and isinstance(errors_raw, str) else errors_raw

        status_icon = {"completed": "✅", "running": "⏳", "failed": "❌"}.get(status, "❓")
        time_str = started[:16].replace("T", " ") if started else "—"

        with st.expander(f"{status_icon}  {time_str}  ·  {', '.join(tickers)}  ·  {status}", expanded=False):
            c1, c2, c3 = st.columns(3)
            c1.metric("Found", articles_found)
            c2.metric("Analyzed", articles_analyzed)
            c3.metric("Status", status.capitalize())
            if finished:
                st.caption(f"{started[:19]} → {finished[:19]}")
            if errors:
                st.warning(f"{len(errors)} error(s)")
                for err in errors:
                    st.code(err, language=None)

    # Per-Ticker
    section_header("Per-Ticker Drill-down")
    with get_db() as conn:
        snapshots = get_latest_snapshots(conn)
    ticker_list = [s["ticker"] for s in snapshots]

    if ticker_list:
        selected = st.selectbox("Ticker", ticker_list, key="log_ticker")
        if selected:
            with get_db() as conn:
                sents = get_sentiments_for_ticker(conn, selected)
            if sents:
                df = pd.DataFrame(sents)
                cols = ["analyzed_at", "sentiment_label", "confidence", "source_domain", "source_tier", "weighted_score", "method", "title"]
                avail = [c for c in cols if c in df.columns]
                st.dataframe(df[avail], width="stretch", height=400)
            else:
                st.info(f"No data for {selected}")

    # Source Performance
    section_header("Source Performance")
    with get_db() as conn:
        all_sents = get_all_sentiments(conn, limit=500)
    if all_sents:
        df = pd.DataFrame(all_sents)
        if "source_weight" in df.columns:
            source_stats = df.groupby("source_domain").agg(
                articles=("source_domain", "count"),
                avg_confidence=("confidence", "mean"),
                avg_weight=("source_weight", "mean"),
            ).reset_index().sort_values("articles", ascending=False)
        else:
            source_stats = df.groupby("source_domain").agg(
                articles=("source_domain", "count"),
                avg_confidence=("confidence", "mean"),
            ).reset_index().sort_values("articles", ascending=False)
        st.dataframe(source_stats, width="stretch")


# ---------------------------------------------------------------------------
# Tab: Settings
# ---------------------------------------------------------------------------
def render_settings():

    cfg = get_config()
    user_cfg = load_user_config()
    changes: dict = {}

    # ── Watchlist ──
    section_header("Watchlist")
    current_watchlist = cfg.get("watchlist", DEFAULT_WATCHLIST)
    watchlist_str = st.text_area(
        "Tickers (comma or newline separated)",
        value=", ".join(current_watchlist),
        height=72,
        help="Examples: AAPL, TSLA, $SPX, BBCA.JK",
    )
    new_watchlist = [t.strip().upper() for t in watchlist_str.replace("\n", ",").split(",") if t.strip()]
    if new_watchlist != current_watchlist:
        changes["watchlist"] = new_watchlist

    # ── LLM Provider ──
    section_header("LLM Provider")
    provider_options = ["gemini", "openai"]
    current_provider = cfg.get("llm_provider", "gemini")
    provider_idx = provider_options.index(current_provider) if current_provider in provider_options else 0

    p1, p2 = st.columns(2)
    with p1:
        new_provider = st.selectbox("Provider", provider_options, index=provider_idx)
        if new_provider != current_provider:
            changes["llm_provider"] = new_provider
    with p2:
        if new_provider == "gemini":
            m = st.text_input("Model", value=cfg.get("gemini_model", GEMINI_MODEL))
            if m != cfg.get("gemini_model"):
                changes["gemini_model"] = m
        else:
            m = st.text_input("Model", value=cfg.get("openai_model", OPENAI_MODEL))
            if m != cfg.get("openai_model"):
                changes["openai_model"] = m

    k1, k2 = st.columns(2)
    with k1:
        gk = st.text_input("Gemini API Key", value=cfg.get("gemini_api_key", ""), type="password",
                            help="https://aistudio.google.com/apikey")
        if gk != cfg.get("gemini_api_key"):
            changes["gemini_api_key"] = gk
    with k2:
        ok = st.text_input("OpenAI API Key", value=cfg.get("openai_api_key", ""), type="password")
        if ok != cfg.get("openai_api_key"):
            changes["openai_api_key"] = ok

    # ── Thresholds ──
    section_header("Thresholds")
    t1, t2, t3 = st.columns(3)
    with t1:
        ct = st.slider("Confidence Threshold", 0.0, 1.0,
                        value=float(cfg.get("local_confidence_threshold", LOCAL_CONFIDENCE_THRESHOLD)),
                        step=0.05, help="Below this → external LLM")
        if ct != cfg.get("local_confidence_threshold"):
            changes["local_confidence_threshold"] = ct
    with t2:
        bt = st.slider("Bullish Threshold", 0.0, 0.5,
                        value=float(cfg.get("bullish_threshold", BULLISH_THRESHOLD)),
                        step=0.05, help="Score above this = Bullish")
        if bt != cfg.get("bullish_threshold"):
            changes["bullish_threshold"] = bt
    with t3:
        et = st.slider("Bearish Threshold", -0.5, 0.0,
                        value=float(cfg.get("bearish_threshold", BEARISH_THRESHOLD)),
                        step=0.05, help="Score below this = Bearish")
        if et != cfg.get("bearish_threshold"):
            changes["bearish_threshold"] = et

    # ── Scraper Settings ──
    section_header("Scraper")
    current_range = cfg.get("scrape_date_range", SCRAPE_DATE_RANGE)
    range_keys = list(SCRAPE_DATE_RANGE_OPTIONS.keys())
    range_labels = list(SCRAPE_DATE_RANGE_OPTIONS.values())
    range_idx = range_keys.index(current_range) if current_range in range_keys else 1
    selected_range_label = st.selectbox(
        "Date Range",
        range_labels,
        index=range_idx,
        help="Only scrape articles published within this time window",
    )
    new_range = range_keys[range_labels.index(selected_range_label)]
    if new_range != current_range:
        changes["scrape_date_range"] = new_range

    # ── Ollama ──
    section_header("Local Summarization")
    om = st.text_input("Ollama Model", value=cfg.get("ollama_model", OLLAMA_MODEL),
                        help="e.g. mistral, llama3, phi3")
    if om != cfg.get("ollama_model"):
        changes["ollama_model"] = om

    # ── Source Registry ──
    section_header("Source Registry")
    current_registry = cfg.get("source_registry", SOURCE_REGISTRY)
    registry_data = [
        {"Domain": d, "Label": info.get("label", d), "Tier": info.get("tier", 3)}
        for d, info in current_registry.items()
    ]
    df_reg = pd.DataFrame(registry_data)
    edited_df = st.data_editor(
        df_reg, width="stretch", num_rows="dynamic",
        column_config={
            "Tier": st.column_config.SelectboxColumn("Tier", options=[1, 2, 3], required=True),
        },
    )
    new_registry = {}
    for _, row in edited_df.iterrows():
        domain = str(row["Domain"]).strip()
        if domain:
            new_registry[domain] = {"tier": int(row["Tier"]), "label": str(row["Label"]).strip()}
    if new_registry != current_registry:
        changes["source_registry"] = new_registry

    # ── Actions ──
    st.markdown("")  # spacer
    a1, a2 = st.columns(2)
    with a1:
        if st.button("💾  Save Settings", type="primary", disabled=not changes, width="stretch"):
            save_user_config({**user_cfg, **changes})
            st.success("Settings saved")
            st.rerun()
    with a2:
        if st.button("↻  Reset to Defaults", width="stretch"):
            save_user_config({})
            st.success("Reset to defaults")
            st.rerun()

    if changes:
        st.info(f"Pending changes: {', '.join(changes.keys())}")

    # ── Ticker Profiles ──
    section_header("Ticker Profiles")
    st.caption("Cached LLM-generated profiles for each ticker. These determine scraping locale, sector news keywords, and relevance filtering.")

    with get_db() as conn:
        profiles = get_all_ticker_profiles(conn)

    if profiles:
        for profile in profiles:
            keywords = ", ".join(profile.get("related_keywords", [])[:5])
            queries = ", ".join(profile.get("search_queries", [])[:3])
            col_info, col_btn = st.columns([5, 1])
            with col_info:
                st.markdown(
                    f"**{profile['ticker']}** · {profile.get('company_name', '?')} "
                    f"· {profile.get('exchange', '?')} ({profile.get('country', '?')}) "
                    f"· *{profile.get('sector', '?')}*"
                )
                st.caption(f"Keywords: {keywords}  ·  Queries: {queries}")
            with col_btn:
                if st.button("🔄", key=f"reprofile_{profile['ticker']}", help=f"Re-profile {profile['ticker']}"):
                    with st.spinner(f"Re-profiling {profile['ticker']}…"):
                        from ticker_profile import reprofile_ticker
                        new_profile = reprofile_ticker(profile["ticker"])
                        if new_profile:
                            st.success(f"Re-profiled {profile['ticker']}: {new_profile.get('company_name', '')}")
                        else:
                            st.error(f"Failed to re-profile {profile['ticker']}")
                    st.rerun()
    else:
        st.info("No ticker profiles cached yet. Run the pipeline to generate profiles.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    with st.sidebar:
        st.title("📈 StockMood")
        st.caption("Hybrid Local-First Sentiment Crawler")
        st.markdown("---")

        cfg = get_config()
        st.markdown("**Watchlist**")
        wl = cfg.get("watchlist", [])
        st.code("  ".join(wl) if wl else "None", language=None)
        st.markdown("")

        provider = cfg.get("llm_provider", "gemini").capitalize()
        threshold = cfg.get("local_confidence_threshold", 0.70)
        st.markdown(f"**Provider** &nbsp; `{provider}`")
        st.markdown(f"**Threshold** &nbsp; `{threshold}`")
        st.markdown("---")
        st.caption("v1.0 · Local-First · FinBERT + LLM Bridge")

    tab1, tab2, tab3 = st.tabs(["📊  Dashboard", "📋  Activity Log", "⚙️  Settings"])
    with tab1:
        render_dashboard()
    with tab2:
        render_activity_log()
    with tab3:
        render_settings()


if __name__ == "__main__":
    main()
