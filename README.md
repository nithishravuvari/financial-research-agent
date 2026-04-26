# Financial Research Agent

A **multi-agent pipeline** that generates structured investment briefs for any stock ticker in ~20 seconds.

Enter a ticker → four specialist agents run in parallel → GPT-4o-mini synthesises everything into a clean report.


![Tests](https://github.com/nithishravuvari/financial-research-agent/actions/workflows/test.yml/badge.svg)

---

## Screenshots

**Search interface + live pipeline execution**
![Search and pipeline](assets/screenshot-search.png)

**Investment brief - price strip, executive summary, sentiment**
![Brief output](assets/screenshot-brief.png)

**Key risks, cited sources, data gaps**
![Risks and sources](assets/screenshot-risks.png)

---

## What it does

| Agent | Data source | What it fetches |
|---|---|---|
| News agent | NewsAPI / Yahoo Finance RSS | 10 recent articles |
| SEC agent | SEC EDGAR (free API) | Latest 10-K filing — business description + risk factors |
| Price agent | yfinance | 90-day price history, 30/90-day returns, 52-week high/low |
| Sentiment agent | FinBERT (local) | Positive/negative/neutral scores across news + SEC text |
| Synthesis agent | Azure GPT-4o-mini | Structured investment brief with citations |

---

## Architecture

```
User enters ticker
      ↓
  Orchestrator (LangGraph StateGraph)
      ↓
  ┌─────────────┬──────────────┬─────────────┐
  │ News agent  │  SEC agent   │ Price agent │
  └─────────────┴──────────────┴─────────────┘
      ↓ conditional edge — retry on transient errors
  Sentiment agent (FinBERT, local)
      ↓
  Synthesis agent (Azure GPT-4o-mini, JSON mode)
      ↓
  Investment brief (Pydantic-validated)
```

The orchestrator uses a **conditional edge** — after all data agents complete, it inspects `state["errors"]`. Transient failures (network timeouts) trigger a retry. Permanent failures (no 10-K for an ETF) are logged as data gaps and the pipeline continues with available data.

---

## Quick start

```bash
git clone https://github.com/nithishravuvari/financial-research-agent
cd financial-research-agent

python -m venv venv
# Windows:
venv\Scripts\Activate.ps1
# Mac/Linux:
source venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
# Edit .env with your API keys
```

### Run from terminal
```bash
python -m agents.orchestrator
```

### Run the API
```bash
uvicorn api.main:app --reload --port 8000
# Open http://localhost:8000/docs for Swagger UI
```

### Run the Streamlit UI
```bash
# Terminal 1
uvicorn api.main:app --port 8000

# Terminal 2
streamlit run ui/app.py
```

### Run the eval script
```bash
python -m eval.eval
python -m eval.eval --tickers AAPL MSFT NVDA GOOGL TSLA
```

### Run tests
```bash
python -m pytest tests/ -v --tb=short --asyncio-mode=auto
```

---

## Environment variables

Create a `.env` file in the project root:

```dotenv
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_API_KEY=your-key
AZURE_OPENAI_API_VERSION=2024-12-01-preview
AZURE_OPENAI_DEPLOYMENT=gpt-4o-mini

NEWS_API_KEY=your-newsapi-key   # free at newsapi.org; optional (falls back to Yahoo RSS)
```

---

## Project structure

```
financial-research-agent/
├── agents/
│   ├── state.py            # Shared LangGraph TypedDict state
│   ├── orchestrator.py     # StateGraph with conditional retry logic
│   ├── news_agent.py       # NewsAPI + Yahoo RSS fallback
│   ├── sec_agent.py        # SEC EDGAR 10-K parser
│   ├── price_agent.py      # yfinance price history
│   ├── sentiment_agent.py  # FinBERT sentiment scoring
│   └── synthesis_agent.py  # Azure GPT-4o-mini brief generation
├── api/
│   ├── main.py             # FastAPI — /research + /research/stream (SSE)
│   └── models.py           # Pydantic request/response schemas
├── ui/
│   └── app.py              # Streamlit frontend
├── tools/
│   ├── scraper.py          # News scraping
│   ├── edgar.py            # SEC EDGAR API client
│   ├── finance.py          # yfinance wrapper
│   └── sentiment.py        # FinBERT pipeline
├── eval/
│   └── eval.py             # Pipeline evaluation script
├── tests/                  # 79 tests, all mocked
└── .github/workflows/      # CI — runs tests on every push
```

---

## Eval results

```
Ticker    News   SEC  Price  Sent  Brief    Time  Pass
AAPL         ✓     ✓      ✓     ✓  100%   29.95s  PASS
MSFT         ✓     ✓      ✓     ✓  100%   13.15s  PASS
NVDA         ✓     ✓      ✓     ✓  100%   15.65s  PASS
GOOGL        ✓     ✓      ✓     ✓  100%   12.52s  PASS
TSLA         ✓     ✓      ✓     ✓  100%   12.87s  PASS

Overall pass rate  : 100%
Avg total latency  : 16.8s
```

---

## Tech stack

- **LangGraph**: StateGraph orchestration with conditional edges and retry
- **FinBERT** (ProsusAI): domain-specific financial sentiment, runs locally
- **SEC EDGAR API**: free, no key required
- **yfinance**: real-time price data
- **Azure OpenAI**: GPT-4o-mini for synthesis, JSON mode output
- **FastAPI**: REST API with Server-Sent Events streaming
- **Streamlit**: frontend with live agent progress
- **Pydantic**: typed output validation
- **tenacity**: retry with exponential backoff
- **pytest**: 79 tests, all HTTP mocked