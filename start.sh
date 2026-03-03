#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────
#  StockMood — Startup Script
#  Spins up the full local environment in one command.
# ──────────────────────────────────────────────────────────
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
RED='\033[0;31m'
DIM='\033[2m'
RESET='\033[0m'

info()  { echo -e "${CYAN}▸${RESET} $1"; }
ok()    { echo -e "${GREEN}✓${RESET} $1"; }
warn()  { echo -e "${YELLOW}⚠${RESET} $1"; }
fail()  { echo -e "${RED}✗${RESET} $1"; }
header(){ echo -e "\n${GREEN}━━━ $1 ━━━${RESET}"; }

# ──────────────────────────────────────────────────────────
# 1. Python virtual environment
# ──────────────────────────────────────────────────────────
header "Python Environment"

if [ ! -d "venv" ]; then
    info "Creating virtual environment…"
    python3 -m venv venv
    ok "Virtual environment created"
else
    ok "Virtual environment exists"
fi

source venv/bin/activate
ok "Activated venv ($(python3 --version))"

# ──────────────────────────────────────────────────────────
# 2. Dependencies
# ──────────────────────────────────────────────────────────
header "Dependencies"

info "Installing Python packages…"
pip install -q --upgrade pip
pip install -q -r requirements.txt

# Check if torch is installed (needed for FinBERT)
if python3 -c "import torch" 2>/dev/null; then
    ok "PyTorch installed"
else
    warn "PyTorch not found — installing (this may take a few minutes)…"
    pip install -q torch transformers sentencepiece
    ok "PyTorch + Transformers installed"
fi

# Check if streamlit is installed
if python3 -c "import streamlit" 2>/dev/null; then
    ok "Streamlit installed"
else
    info "Installing Streamlit…"
    pip install -q streamlit
    ok "Streamlit installed"
fi

# Check google-genai
if python3 -c "from google import genai" 2>/dev/null; then
    ok "Google GenAI SDK installed"
else
    info "Installing Google GenAI SDK…"
    pip install -q google-genai
    ok "Google GenAI SDK installed"
fi

ok "All dependencies ready"

# ──────────────────────────────────────────────────────────
# 3. Environment file
# ──────────────────────────────────────────────────────────
header "Configuration"

if [ ! -f ".env" ]; then
    if [ -f ".env.example" ]; then
        cp .env.example .env
        warn "Created .env from template — edit it to add your API keys"
    else
        warn "No .env file found — external LLM bridge won't work without API keys"
    fi
else
    ok ".env file exists"
fi

# ──────────────────────────────────────────────────────────
# 4. Database
# ──────────────────────────────────────────────────────────
header "Database"

mkdir -p data
info "Initializing SQLite database…"
python3 -c "from database import init_db; init_db(); print('done')" > /dev/null 2>&1
ok "Database ready at data/stockmood.db"

# ──────────────────────────────────────────────────────────
# 5. Ollama (optional)
# ──────────────────────────────────────────────────────────
header "Ollama (Local Summarization)"

OLLAMA_RUNNING=false

if command -v ollama &> /dev/null; then
    ok "Ollama is installed"

    # Check if Ollama server is already running
    if curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
        ok "Ollama server is running"
        OLLAMA_RUNNING=true
    else
        info "Starting Ollama server in background…"
        ollama serve > /dev/null 2>&1 &
        OLLAMA_PID=$!
        sleep 2

        if curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
            ok "Ollama server started (PID: $OLLAMA_PID)"
            OLLAMA_RUNNING=true
        else
            warn "Ollama server failed to start — summarization will be skipped"
        fi
    fi

    # Check if a model is available
    if $OLLAMA_RUNNING; then
        MODEL_COUNT=$(curl -s http://localhost:11434/api/tags 2>/dev/null | python3 -c "import sys,json; d=json.load(sys.stdin); print(len(d.get('models',[])))" 2>/dev/null || echo "0")
        if [ "$MODEL_COUNT" -gt "0" ] 2>/dev/null; then
            ok "Ollama has $MODEL_COUNT model(s) available"
        else
            info "No models found — pulling mistral (this may take a few minutes)…"
            ollama pull mistral
            ok "Mistral model pulled"
        fi
    fi
else
    warn "Ollama not installed — local summarization disabled"
    echo -e "  ${DIM}Install: brew install ollama  or  https://ollama.com/download${RESET}"
fi

# ──────────────────────────────────────────────────────────
# 6. Pre-download Sentiment Models
# ──────────────────────────────────────────────────────────
header "Sentiment Models"

# English model: ProsusAI/finbert
info "Checking FinBERT (English)…"
if python3 -c "
from transformers import AutoTokenizer, AutoModelForSequenceClassification
try:
    AutoTokenizer.from_pretrained('ProsusAI/finbert', local_files_only=True)
    print('cached')
except:
    print('downloading')
" 2>/dev/null | grep -q "cached"; then
    ok "FinBERT (English) cached locally"
else
    info "Downloading FinBERT English model (first time only, ~400MB)…"
    python3 -c "
from transformers import AutoTokenizer, AutoModelForSequenceClassification
AutoTokenizer.from_pretrained('ProsusAI/finbert')
AutoModelForSequenceClassification.from_pretrained('ProsusAI/finbert')
print('done')
"
    ok "FinBERT (English) downloaded"
fi

# Indonesian model: w11wo/indonesian-roberta-base-sentiment-classifier
info "Checking Indonesian RoBERTa sentiment model…"
if python3 -c "
from transformers import AutoTokenizer, AutoModelForSequenceClassification
try:
    AutoTokenizer.from_pretrained('w11wo/indonesian-roberta-base-sentiment-classifier', local_files_only=True)
    print('cached')
except:
    print('downloading')
" 2>/dev/null | grep -q "cached"; then
    ok "Indonesian RoBERTa cached locally"
else
    info "Downloading Indonesian RoBERTa model (first time only, ~500MB)…"
    python3 -c "
from transformers import AutoTokenizer, AutoModelForSequenceClassification
AutoTokenizer.from_pretrained('w11wo/indonesian-roberta-base-sentiment-classifier')
AutoModelForSequenceClassification.from_pretrained('w11wo/indonesian-roberta-base-sentiment-classifier')
print('done')
"
    ok "Indonesian RoBERTa downloaded"
fi

# ──────────────────────────────────────────────────────────
# 7. Launch Dashboard
# ──────────────────────────────────────────────────────────
header "Launching StockMood"

echo ""
echo -e "  ${GREEN}╔══════════════════════════════════════════════╗${RESET}"
echo -e "  ${GREEN}║${RESET}   📈 ${CYAN}StockMood${RESET} is starting…                    ${GREEN}║${RESET}"
echo -e "  ${GREEN}║${RESET}                                              ${GREEN}║${RESET}"
echo -e "  ${GREEN}║${RESET}   Dashboard:  ${YELLOW}http://localhost:8501${RESET}          ${GREEN}║${RESET}"
if $OLLAMA_RUNNING; then
echo -e "  ${GREEN}║${RESET}   Ollama:     ${DIM}http://localhost:11434${RESET}          ${GREEN}║${RESET}"
fi
echo -e "  ${GREEN}║${RESET}   Stop:       ${DIM}Ctrl+C${RESET}                          ${GREEN}║${RESET}"
echo -e "  ${GREEN}╚══════════════════════════════════════════════╝${RESET}"
echo ""

exec streamlit run dashboard.py --server.headless true
