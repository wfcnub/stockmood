"""
StockMood - Database Layer
SQLite schema + CRUD operations.
"""

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from contextlib import contextmanager

from config import DB_PATH


def get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    """Create a new database connection with row factory."""
    path = db_path or DB_PATH
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


@contextmanager
def get_db(db_path: Path | None = None):
    """Context manager for database connections."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | None = None) -> None:
    """Create all tables if they don't exist."""
    with get_db(db_path) as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS articles (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker        TEXT NOT NULL,
                source_url    TEXT UNIQUE NOT NULL,
                source_domain TEXT NOT NULL,
                source_tier   INTEGER NOT NULL DEFAULT 3,
                title         TEXT,
                content       TEXT,
                published_at  TIMESTAMP,
                scraped_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS sentiment_results (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                article_id      INTEGER NOT NULL REFERENCES articles(id),
                sentiment_label TEXT NOT NULL,
                confidence      REAL NOT NULL,
                source_weight   REAL NOT NULL,
                weighted_score  REAL NOT NULL,
                method          TEXT NOT NULL DEFAULT 'local_finbert',
                raw_scores      TEXT,
                analyzed_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS ticker_snapshots (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker          TEXT NOT NULL,
                final_sentiment TEXT NOT NULL,
                final_score     REAL NOT NULL,
                article_count   INTEGER NOT NULL DEFAULT 0,
                bull_count      INTEGER NOT NULL DEFAULT 0,
                bear_count      INTEGER NOT NULL DEFAULT 0,
                neutral_count   INTEGER NOT NULL DEFAULT 0,
                snapshot_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS pipeline_runs (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                started_at    TIMESTAMP NOT NULL,
                finished_at   TIMESTAMP,
                tickers       TEXT NOT NULL,
                articles_found INTEGER DEFAULT 0,
                articles_analyzed INTEGER DEFAULT 0,
                errors        TEXT,
                status        TEXT NOT NULL DEFAULT 'running'
            );

            CREATE TABLE IF NOT EXISTS ticker_profiles (
                ticker           TEXT PRIMARY KEY,
                company_name     TEXT,
                exchange         TEXT,
                sector           TEXT,
                industry         TEXT,
                country          TEXT,
                related_keywords TEXT,
                search_queries   TEXT,
                profile_source   TEXT DEFAULT 'gemini',
                created_at       TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE INDEX IF NOT EXISTS idx_articles_ticker ON articles(ticker);
            CREATE INDEX IF NOT EXISTS idx_articles_domain ON articles(source_domain);
            CREATE INDEX IF NOT EXISTS idx_sentiment_article ON sentiment_results(article_id);
            CREATE INDEX IF NOT EXISTS idx_snapshots_ticker ON ticker_snapshots(ticker);
            CREATE INDEX IF NOT EXISTS idx_pipeline_runs_started ON pipeline_runs(started_at);
        """)


# ---------------------------------------------------------------------------
# Articles CRUD
# ---------------------------------------------------------------------------
def insert_article(
    conn: sqlite3.Connection,
    ticker: str,
    source_url: str,
    source_domain: str,
    source_tier: int,
    title: str | None = None,
    content: str | None = None,
    published_at: str | None = None,
) -> int | None:
    """Insert an article. Returns the row id, or None if duplicate."""
    try:
        cur = conn.execute(
            """INSERT INTO articles (ticker, source_url, source_domain, source_tier, title, content, published_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (ticker, source_url, source_domain, source_tier, title, content, published_at),
        )
        return cur.lastrowid
    except sqlite3.IntegrityError:
        # Duplicate URL – skip
        return None


def get_unanalyzed_articles(conn: sqlite3.Connection, ticker: str | None = None) -> list[dict]:
    """Get articles that haven't been sentiment-analyzed yet."""
    query = """
        SELECT a.* FROM articles a
        LEFT JOIN sentiment_results s ON a.id = s.article_id
        WHERE s.id IS NULL
    """
    params: list = []
    if ticker:
        query += " AND a.ticker = ?"
        params.append(ticker)
    query += " ORDER BY a.published_at DESC, a.scraped_at DESC"
    rows = conn.execute(query, params).fetchall()
    return [dict(r) for r in rows]


def get_articles_for_ticker(conn: sqlite3.Connection, ticker: str, limit: int = 50) -> list[dict]:
    """Get recent articles for a ticker."""
    rows = conn.execute(
        "SELECT * FROM articles WHERE ticker = ? ORDER BY scraped_at DESC LIMIT ?",
        (ticker, limit),
    ).fetchall()
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Sentiment Results CRUD
# ---------------------------------------------------------------------------
def insert_sentiment(
    conn: sqlite3.Connection,
    article_id: int,
    sentiment_label: str,
    confidence: float,
    source_weight: float,
    weighted_score: float,
    method: str = "local_finbert",
    raw_scores: dict | None = None,
) -> int:
    """Insert a sentiment result."""
    cur = conn.execute(
        """INSERT INTO sentiment_results
           (article_id, sentiment_label, confidence, source_weight, weighted_score, method, raw_scores)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (
            article_id,
            sentiment_label,
            confidence,
            source_weight,
            weighted_score,
            method,
            json.dumps(raw_scores) if raw_scores else None,
        ),
    )
    return cur.lastrowid


def get_sentiments_for_ticker(conn: sqlite3.Connection, ticker: str) -> list[dict]:
    """Get all sentiment results for a ticker (with article info)."""
    rows = conn.execute(
        """SELECT s.*, a.ticker, a.source_url, a.source_domain, a.title, a.source_tier,
                  a.published_at, a.scraped_at
           FROM sentiment_results s
           JOIN articles a ON s.article_id = a.id
           WHERE a.ticker = ?
           ORDER BY a.published_at DESC, s.analyzed_at DESC""",
        (ticker,),
    ).fetchall()
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Ticker Snapshots CRUD
# ---------------------------------------------------------------------------
def insert_snapshot(
    conn: sqlite3.Connection,
    ticker: str,
    final_sentiment: str,
    final_score: float,
    article_count: int,
    bull_count: int,
    bear_count: int,
    neutral_count: int,
) -> int:
    """Insert a ticker snapshot."""
    cur = conn.execute(
        """INSERT INTO ticker_snapshots
           (ticker, final_sentiment, final_score, article_count, bull_count, bear_count, neutral_count)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (ticker, final_sentiment, final_score, article_count, bull_count, bear_count, neutral_count),
    )
    return cur.lastrowid


def get_latest_snapshots(conn: sqlite3.Connection) -> list[dict]:
    """Get the most recent snapshot for each ticker."""
    rows = conn.execute(
        """SELECT * FROM ticker_snapshots
           WHERE id IN (
               SELECT MAX(id) FROM ticker_snapshots GROUP BY ticker
           )
           ORDER BY ticker"""
    ).fetchall()
    return [dict(r) for r in rows]


def get_snapshot_history(conn: sqlite3.Connection, ticker: str, limit: int = 30) -> list[dict]:
    """Get snapshot history for a ticker (for charts)."""
    rows = conn.execute(
        "SELECT * FROM ticker_snapshots WHERE ticker = ? ORDER BY snapshot_at DESC LIMIT ?",
        (ticker, limit),
    ).fetchall()
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Pipeline Runs CRUD (Activity Log)
# ---------------------------------------------------------------------------
def insert_pipeline_run(conn: sqlite3.Connection, tickers: list[str]) -> int:
    """Start a new pipeline run log entry."""
    cur = conn.execute(
        "INSERT INTO pipeline_runs (started_at, tickers) VALUES (?, ?)",
        (datetime.now().isoformat(), json.dumps(tickers)),
    )
    return cur.lastrowid


def update_pipeline_run(
    conn: sqlite3.Connection,
    run_id: int,
    articles_found: int = 0,
    articles_analyzed: int = 0,
    errors: list[str] | None = None,
    status: str = "completed",
) -> None:
    """Update a pipeline run with results."""
    conn.execute(
        """UPDATE pipeline_runs
           SET finished_at = ?, articles_found = ?, articles_analyzed = ?, errors = ?, status = ?
           WHERE id = ?""",
        (
            datetime.now().isoformat(),
            articles_found,
            articles_analyzed,
            json.dumps(errors) if errors else None,
            status,
            run_id,
        ),
    )


def get_pipeline_runs(conn: sqlite3.Connection, limit: int = 50) -> list[dict]:
    """Get recent pipeline runs for the Activity Log."""
    rows = conn.execute(
        "SELECT * FROM pipeline_runs ORDER BY started_at DESC LIMIT ?",
        (limit,),
    ).fetchall()
    return [dict(r) for r in rows]


def get_all_sentiments(conn: sqlite3.Connection, limit: int = 200) -> list[dict]:
    """Get all sentiment results with article info (for dashboard)."""
    rows = conn.execute(
        """SELECT s.*, a.ticker, a.source_url, a.source_domain, a.title, a.source_tier
           FROM sentiment_results s
           JOIN articles a ON s.article_id = a.id
           ORDER BY s.analyzed_at DESC
           LIMIT ?""",
        (limit,),
    ).fetchall()
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Ticker Profiles CRUD
# ---------------------------------------------------------------------------
def get_ticker_profile(conn: sqlite3.Connection, ticker: str) -> dict | None:
    """Get a cached ticker profile. Returns None if not found."""
    row = conn.execute(
        "SELECT * FROM ticker_profiles WHERE ticker = ?",
        (ticker.upper(),),
    ).fetchone()
    if row:
        profile = dict(row)
        # Parse JSON fields
        for field in ("related_keywords", "search_queries"):
            if profile.get(field):
                try:
                    profile[field] = json.loads(profile[field])
                except (json.JSONDecodeError, TypeError):
                    profile[field] = []
            else:
                profile[field] = []
        return profile
    return None


def upsert_ticker_profile(conn: sqlite3.Connection, ticker: str, profile: dict) -> None:
    """Insert or update a ticker profile."""
    conn.execute(
        """INSERT INTO ticker_profiles
           (ticker, company_name, exchange, sector, industry, country,
            related_keywords, search_queries, profile_source)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT(ticker) DO UPDATE SET
            company_name = excluded.company_name,
            exchange = excluded.exchange,
            sector = excluded.sector,
            industry = excluded.industry,
            country = excluded.country,
            related_keywords = excluded.related_keywords,
            search_queries = excluded.search_queries,
            profile_source = excluded.profile_source,
            created_at = CURRENT_TIMESTAMP""",
        (
            ticker.upper(),
            profile.get("company_name", ""),
            profile.get("exchange", ""),
            profile.get("sector", ""),
            profile.get("industry", ""),
            profile.get("country", ""),
            json.dumps(profile.get("related_keywords", [])),
            json.dumps(profile.get("search_queries", [])),
            profile.get("profile_source", "gemini"),
        ),
    )


def delete_ticker_profile(conn: sqlite3.Connection, ticker: str) -> bool:
    """Delete a ticker profile (for re-profiling). Returns True if deleted."""
    cur = conn.execute(
        "DELETE FROM ticker_profiles WHERE ticker = ?",
        (ticker.upper(),),
    )
    return cur.rowcount > 0


def get_all_ticker_profiles(conn: sqlite3.Connection) -> list[dict]:
    """Get all cached ticker profiles."""
    rows = conn.execute(
        "SELECT * FROM ticker_profiles ORDER BY ticker"
    ).fetchall()
    profiles = []
    for row in rows:
        profile = dict(row)
        for field in ("related_keywords", "search_queries"):
            if profile.get(field):
                try:
                    profile[field] = json.loads(profile[field])
                except (json.JSONDecodeError, TypeError):
                    profile[field] = []
            else:
                profile[field] = []
        profiles.append(profile)
    return profiles


# Auto-init on import
init_db()
