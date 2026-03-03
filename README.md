# 📈 StockMood

**Hybrid Local-First Stock Sentiment Crawler**

A local-first news and sentiment analysis system for stocks and indices. It uses a **dual-model sentiment engine** — `ProsusAI/finbert` for English and `w11wo/indonesian-roberta-base-sentiment-classifier` for Bahasa Indonesia — with **LLM-powered ticker profiling**, **neutral dampening**, **time-decay scoring**, a **dynamic source credibility algorithm**, and an optional **external LLM bridge** (Gemini / OpenAI) for low-confidence results — keeping API costs near zero.

---

## ✨ Features

- **Dual-Model Local NLP** — `ProsusAI/finbert` for English, `w11wo/indonesian-roberta-base-sentiment-classifier` for Indonesian, auto-detected via `langdetect`
- **LLM Ticker Profiling** — Gemini auto-identifies exchange, sector, company name, and macro keywords on first run (cached in DB)
- **Smart Scraping** — Locale-aware Google News (`gl=ID` for JCI), Yahoo `.JK` suffix, relevance filtering, and sector/macro news
- **Neutral Dampening** — Reduces false neutrals with a 15% neutral penalty + margin override when pos+neg signal exceeds neutral
- **Dynamic Watchlist** — Track any combination of US stocks, IHSG tickers, and indices (`AAPL`, `BBCA`, `$SPX`)
- **Multi-Source Scraping** — Google News RSS, Yahoo Finance, CNBC Indonesia, Kontan, Twitter/X (with date extraction)
- **Dynamic Source Credibility** — Weights computed from tier + recency + engagement + consistency (not hardcoded)
- **Hybrid LLM Bridge** — Calls external LLM when local confidence < 0.70 **or** when neutral looks suspicious (raw directional signal ≥ 0.25)
- **Time-Decay Aggregation** — Fresh articles weighted more heavily (1.0× at <6h → 0.15× at 7d+), neutrals excluded from average
- **Time-Tagged Narration** — Sentiment details show freshness like `"2 bullish (1 [now], 1 [today])"`
- **Pluggable LLM Providers** — Gemini Flash (default), OpenAI, or add your own via abstract base class
- **Bull/Bear Classifier** — Outputs `Bullish`, `Bearish`, or `Neutral` with confidence score (0.0–1.0)
- **Streamlit Web Dashboard** — Sentiment cards, charts, activity log, ticker profile management, and full settings
- **SQLite Storage** — All data persisted locally, no cloud dependency

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────────┐
│              LLM TICKER PROFILING (Gemini)                │
│   Auto-detect: exchange, sector, company, keywords       │
│   Cached in DB · Re-profile via dashboard button         │
└────────────────────────┬─────────────────────────────────┘
                         │ profile
                         ▼
┌──────────────────────────────────────────────────────────┐
│                 SMART SCRAPER ENGINE                      │
│  Google News RSS (locale-aware) · Yahoo Finance (.JK)    │
│  IHSG Sources · Macro/Sector News · X/Twitter            │
│  + Relevance Filter (no cross-market noise)              │
└────────────────────────┬─────────────────────────────────┘
                         │ articles
                         ▼
┌──────────────────────────────────────────────────────────┐
│       DUAL SENTIMENT ENGINE (Auto Language Detection)    │
│   English → ProsusAI/finbert                             │
│   Bahasa  → w11wo/indonesian-roberta-base-sentiment      │
│   + neutral dampening (0.85×) + margin override          │
└────────────┬──────────────┬──────────────┬──────────────┘
             │ conf ≥ 0.70  │ conf < 0.70  │ suspicious
             │ & not        │              │ neutral
             │ suspicious   │              │ (raw signal
             │              │              │  ≥ 0.25)
             ▼              ▼              ▼
    ┌──────────────┐  ┌──────────────────────────┐
    │  USE LOCAL    │  │    HYBRID LLM BRIDGE     │
    │  RESULT       │  │  1. Ollama summarizes    │
    └──────┬───────┘  │  2. Gemini/OpenAI calls  │
           │          └────────────┬─────────────┘
           ▼                       ▼
┌──────────────────────────────────────────────────────────┐
│            CREDIBILITY SCORER (Dynamic Weights)          │
│     base_tier + recency + engagement + consistency       │
│     weighted_score = sentiment × weight × confidence     │
└────────────────────────┬─────────────────────────────────┘
                         ▼
┌──────────────────────────────────────────────────────────┐
│         AGGREGATION ENGINE (Time-Decay + Conflict)       │
│     neutrals excluded · time-decay weighting             │
│     > +0.15 → Bullish | < -0.15 → Bearish | else Neutral│
│     time-tagged details: "2 bullish (1 [now], 1 [today])"│
└────────────────────────┬─────────────────────────────────┘
                         ▼
                  ┌─────────────┐
                  │   SQLite DB  │
                  │  + Dashboard │
                  └─────────────┘
```

---

## 📁 Project Structure

```
stockmood/
├── config.py              # Watchlist, source registry, thresholds, model config
├── database.py            # SQLite schema (5 tables) + CRUD operations
├── scraper.py             # Smart multi-source scraper (locale-aware, macro news, relevance filter)
├── sentiment.py           # Dual sentiment engine (EN: FinBERT + ID: RoBERTa) + dampening
├── ticker_profile.py      # LLM-based ticker profiling (exchange, sector, keywords)
├── credibility.py         # Dynamic credibility scorer
├── aggregator.py          # Time-decay weighted conflict resolution
├── bridge.py              # Hybrid LLM bridge + suspicious neutral recheck
├── main.py                # CLI pipeline orchestrator
├── dashboard.py           # Streamlit web GUI (3 tabs + ticker profiles)
├── llm_providers/
│   ├── base.py            # Abstract LLM provider interface
│   ├── gemini.py          # Google Gemini implementation
│   └── openai_provider.py # OpenAI implementation
├── tests/
│   ├── test_sentiment.py  # Dual-model + language detection tests
│   ├── test_credibility.py
│   ├── test_aggregator.py # Time-decay + neutral exclusion tests
│   └── test_bridge.py     # Neutral recheck tests
├── data/
│   └── stockmood.db       # SQLite database (auto-created)
├── requirements.txt
├── .env.example
├── start.sh               # One-command setup & launch
└── README.md
```

---

## 🚀 Quick Start

### One-Command Setup

```bash
git clone <your-repo-url>
cd stockmood
./start.sh
```

`start.sh` handles everything automatically:

| Step | What it does |
|------|-------------|
| **1. Venv** | Creates `venv/` if it doesn't exist, activates it |
| **2. Dependencies** | Installs `requirements.txt` + PyTorch + Streamlit + Google GenAI |
| **3. .env** | Copies `.env.example` → `.env` if missing |
| **4. Database** | Creates `data/stockmood.db` with all tables (incl. `ticker_profiles`) |
| **5. Ollama** | Starts server + pulls `mistral` model (if Ollama is installed) |
| **6. Models** | Downloads FinBERT English (~400MB) + Indonesian RoBERTa (~500MB), first run only |
| **7. Dashboard** | Launches Streamlit at `http://localhost:8501` |

> **Stop everything:** Press `Ctrl+C`. Ollama server will stop automatically.

---

### Manual Setup (step-by-step)

#### 1. Clone & Setup

```bash
git clone <your-repo-url>
cd stockmood
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

> **Note:** Sentiment models require `torch` and `transformers`. Install separately if not in requirements:
> ```bash
> pip install torch transformers sentencepiece
> ```

#### 2. Configure API Keys

```bash
cp .env.example .env
```

Edit `.env` and add your API key(s):

```env
GEMINI_API_KEY=your_key_here
OPENAI_API_KEY=your_key_here   # optional
```

> **Gemini API key is recommended** — it powers ticker profiling (auto-detects exchange & sector) and the LLM bridge for low-confidence results. The system works offline with the local models alone, but profiling and smart scraping won't be available.

#### 3. Run the CLI Pipeline

```bash
# Default watchlist (BBCA, BMRI, TLKM, BBRI, ASII)
python main.py

# Specific tickers
python main.py --tickers AAPL MSFT GOOGL

# IHSG tickers (auto-profiled: locale=ID, Yahoo=.JK, macro news)
python main.py --tickers BBCA BMRI ENRG

# Fast mode (titles only, skip full article extraction)
python main.py --tickers AAPL --no-content
```

#### 4. Launch the Web Dashboard

```bash
pip install streamlit
streamlit run dashboard.py
```

The dashboard has **3 tabs**:

| Tab | What it does |
|-----|-------------|
| **📊 Dashboard** | Run the full pipeline from the GUI, view sentiment cards, history charts, source distribution, and article table |
| **📋 Activity Log** | Pipeline run history, per-ticker drill-down, source performance stats |
| **⚙️ Settings** | Edit watchlist, LLM provider, API keys, thresholds, source registry, and **manage ticker profiles** (re-profile button) |

**Running from the GUI:** On the Dashboard tab, enter tickers, toggle "Fetch full articles", and click **Run Pipeline Now**. You'll see real-time progress: profile loading → scraping → per-article sentiment → aggregation results — all streamed live.

#### 5. (Optional) Install Ollama for Local Summarization

Ollama runs a local LLM to **summarize long articles before sending them to an external API**, cutting token usage by ~80%. StockMood works without it — articles are sent in full if Ollama isn't available.

#### Install Ollama

**macOS** (Homebrew):
```bash
brew install ollama
```

**macOS / Linux** (official installer):
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

**Windows**: Download the installer from [ollama.com/download](https://ollama.com/download).

#### Pull a model

StockMood defaults to `mistral`, but any model works:

```bash
# Recommended — good balance of speed and quality
ollama pull mistral

# Alternatives
ollama pull llama3          # Meta's Llama 3 (larger, more accurate)
ollama pull phi3            # Microsoft Phi-3 (smaller, faster)
ollama pull gemma2          # Google Gemma 2
```

#### Start the Ollama server

```bash
ollama serve
```

> Ollama runs on `http://localhost:11434` by default. StockMood connects to this automatically — no config needed.

#### Verify it's working

```bash
curl http://localhost:11434/api/tags
```

You should see the models you pulled listed in the response.

#### Change the model in StockMood

Via CLI — edit `config.py`:
```python
OLLAMA_MODEL = "llama3"  # or any model you pulled
```

Via the web dashboard — go to **Settings → Local Summarization** and type the model name.

#### How StockMood uses Ollama

When the hybrid bridge activates (FinBERT confidence < 0.70):

1. The full article (~2000 words) is sent to Ollama
2. Ollama summarizes it to ~200 words locally (free, no API cost)
3. Only the summary is sent to Gemini/OpenAI → **~80% fewer tokens billed**

If Ollama is offline, StockMood skips summarization and sends the full text directly — the pipeline never breaks.

---

## 🎯 Ticker Profiling

On first pipeline run for any ticker, StockMood calls Gemini to auto-generate a **ticker profile**:

```json
{
  "company_name": "Energi Mega Persada Tbk",
  "exchange": "JCI",
  "sector": "Energy",
  "industry": "Oil & Gas Exploration & Production",
  "country": "ID",
  "related_keywords": ["oil price", "crude oil", "OPEC", "aramco", "natural gas"],
  "search_queries": ["energi mega persada", "ENRG saham", "ENRG IDX"]
}
```

This profile drives **three key behaviors**:

| Behavior | How it works |
|----------|-------------|
| **Locale-aware scraping** | JCI tickers → Google News `gl=ID&ceid=ID:id`, Yahoo Finance `.JK` suffix |
| **Macro news** | Related keywords like "oil price" or "OPEC" are scraped — captures macro events (e.g. Iran + Aramco → oil price → ENRG) |
| **Relevance filtering** | Filters out cross-market noise (e.g. UUUU/Energy Fuels appearing for ENRG) using company name + search queries |

Profiles are cached in the `ticker_profiles` DB table. Use the 🔄 **Re-profile** button in **Settings → Ticker Profiles** to regenerate.

---

## 🧠 Sentiment Scoring Pipeline

StockMood uses a multi-layered approach to minimize false neutrals:

| Layer | What it does |
|-------|--------------| 
| **Language Detection** | `langdetect` auto-routes text to the correct model |
| **Neutral Dampening** | Reduces neutral probability by 15% before label selection |
| **Margin Override** | If combined pos+neg mass > neutral, forces a directional pick |
| **Suspicious Neutral Recheck** | Routes to external LLM when model says neutral but raw directional score ≥ 0.25 |
| **Time-Decay Weighting** | Articles scored by freshness: <6h = 1.0×, <24h = 0.85×, <3d = 0.60×, <7d = 0.35×, 7d+ = 0.15× |
| **Neutral Exclusion** | Neutral articles excluded from the directional score average |
| **Time-Tagged Narration** | Detail strings include freshness: `"2 bullish (1 [now], 1 [today]), 1 neutral"` |

---

## 🌐 Source Credibility

Sources are classified into three tiers with dynamic weights:

| Tier | Type | Base Weight | Sources |
|------|------|-------------|---------|
| **1** | Global Finance / Official | 1.00 | Reuters, Bloomberg, FT, WSJ, IDX |
| **2** | General / Regional News | 0.75 | CNBC, Yahoo Finance, MarketWatch, CNBC Indonesia, Bisnis.com, Kontan |
| **3** | Social / Blogs | 0.50 | Reddit, Seeking Alpha, X (Twitter), Stockbit |

Weights are **dynamic**, not hardcoded. Bonuses are applied at runtime:

| Bonus | Condition | Value |
|-------|-----------|-------|
| Recency | Article < 6 hours old | +0.10 |
| Recency | Article < 24 hours old | +0.05 |
| Engagement | Social post with 1000+ interactions | +0.15 |
| Consistency | Source historically aligns with market | +0.10 |

Final weight is clamped to `[0.1, 1.0]`.

---

## 🔀 Pluggable LLM Providers

Switch providers by changing one config value:

```python
# In config or via the Settings tab in the dashboard
LLM_PROVIDER = "gemini"   # or "openai"
```

To add a new provider (e.g., Anthropic), create `llm_providers/anthropic.py`:

```python
from llm_providers.base import BaseLLMProvider

class AnthropicProvider(BaseLLMProvider):
    def analyze_sentiment(self, ticker: str, text: str) -> dict:
        # Your implementation here
        ...

    def is_available(self) -> bool:
        return bool(self._api_key)

    @property
    def name(self) -> str:
        return "Anthropic Claude"
```

Then register it in `llm_providers/__init__.py`.

---

## 🧪 Testing

```bash
source venv/bin/activate

# Run all tests (no GPU needed for bridge, aggregator, credibility)
python -m pytest tests/ -v

# Run sentiment tests only (requires torch + model download)
python -m pytest tests/test_sentiment.py -v

# Run only fast tests (bridge + aggregator + credibility)
python -m pytest tests/test_bridge.py tests/test_aggregator.py tests/test_credibility.py -v
```

---

## 📊 Database Schema

Five SQLite tables:

- **`articles`** — Scraped articles (ticker, URL, domain, tier, content, timestamp)
- **`sentiment_results`** — Model/LLM results (label, confidence, weighted score, method)
- **`ticker_snapshots`** — Aggregated per-ticker sentiment over time
- **`pipeline_runs`** — Activity log for the dashboard (start/end time, article counts, errors)
- **`ticker_profiles`** — LLM-generated profiles (exchange, sector, country, keywords, search queries)

---

## ⚙️ Configuration

All settings can be managed via:

1. **`config.py`** — Code defaults
2. **`data/user_config.json`** — GUI overrides (persisted by the Settings tab)
3. **`.env`** — API keys

The Settings tab in the Streamlit dashboard lets you edit:
- Watchlist
- LLM provider & API keys
- Confidence threshold (when to use external LLM)
- Neutral dampening factor & recheck threshold
- Bullish/bearish classification thresholds
- Ollama model selection
- Source registry (add/remove/reclassify sources)
- **Ticker profiles** (view cached profiles, re-profile with 🔄 button)

---

## 📄 License

MIT
