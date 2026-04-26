# tests/test_orchestrator.py
"""
Tests for the LangGraph orchestrator and individual agent nodes.
All external tools are mocked — no network, no API keys, no model downloads.
"""

import pytest
from unittest.mock import patch, MagicMock
from agents.state import initial_state, ResearchState
from agents.news_agent import news_agent
from agents.sec_agent import sec_agent
from agents.price_agent import price_agent
from agents.sentiment_agent import sentiment_agent
from agents.orchestrator import route_after_agents, retry_node, MAX_RETRIES


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def clean_state():
    return initial_state("NVDA")


@pytest.fixture
def state_with_news(clean_state):
    clean_state["news"] = [
        {"title": "NVDA beats earnings", "description": "Strong data center growth.",
         "url": "https://example.com/1", "published_at": "2025-09-01", "source": "Reuters"},
        {"title": "Nvidia expands AI lineup", "description": "New Blackwell GPUs announced.",
         "url": "https://example.com/2", "published_at": "2025-08-30", "source": "Bloomberg"},
    ]
    return clean_state


@pytest.fixture
def state_with_all_data(state_with_news):
    state_with_news["sec_data"] = {
        "ticker": "NVDA", "cik": "0001045810",
        "filed_date": "2024-03-01",
        "business_description": "NVIDIA designs GPUs for gaming and data centers.",
        "risk_factors": "Competition from AMD and Intel may impact market share.",
        "filing_url": "https://sec.gov/nvda", "error": None,
    }
    state_with_news["price_data"] = {
        "ticker": "NVDA", "current_price": 875.50, "currency": "USD",
        "return_30d": 12.5, "return_90d": 38.2,
        "high_52w": 950.0, "low_52w": 400.0,
        "avg_volume": 45_000_000,
        "price_series": [],
        "company_name": "NVIDIA Corporation",
        "sector": "Technology", "industry": "Semiconductors",
        "market_cap": "$2.15T", "error": None,
    }
    state_with_news["sentiment"] = {
        "overall_signal": "Bullish",
        "overall_confidence": 0.87,
        "sources_scored": 2,
        "news_sentiment": {"signal": "Bullish", "confidence": 0.90, "scores": {}},
        "sec_sentiment": {"signal": "Bearish", "confidence": 0.72, "scores": {}},
    }
    return state_with_news


# ── initial_state tests ───────────────────────────────────────────────────────

class TestInitialState:
    def test_ticker_is_uppercased(self):
        state = initial_state("nvda")
        assert state["ticker"] == "NVDA"

    def test_ticker_is_stripped(self):
        state = initial_state("  AAPL  ")
        assert state["ticker"] == "AAPL"

    def test_all_optional_fields_are_none(self):
        state = initial_state("MSFT")
        assert state["news"] is None
        assert state["sec_data"] is None
        assert state["sentiment"] is None
        assert state["price_data"] is None
        assert state["brief"] is None

    def test_error_list_is_empty(self):
        state = initial_state("MSFT")
        assert state["errors"] == []
        assert state["agent_trace"] == []
        assert state["retry_count"] == 0


# ── news_agent tests ──────────────────────────────────────────────────────────

class TestNewsAgent:
    @patch("agents.news_agent.scrape_news")
    def test_populates_news_on_success(self, mock_scrape, clean_state):
        mock_scrape.return_value = [
            {"title": "NVDA up 5%", "description": "...", "url": "", "published_at": "", "source": "Reuters"}
        ]
        result = news_agent(clean_state)
        assert result["news"] is not None
        assert len(result["news"]) == 1

    @patch("agents.news_agent.scrape_news")
    def test_adds_to_agent_trace(self, mock_scrape, clean_state):
        mock_scrape.return_value = [{"title": "Test", "description": "", "url": "", "published_at": "", "source": "X"}]
        result = news_agent(clean_state)
        assert any("news_agent" in t for t in result["agent_trace"])

    @patch("agents.news_agent.scrape_news")
    def test_sets_empty_list_on_failure(self, mock_scrape, clean_state):
        mock_scrape.side_effect = Exception("Network error")
        result = news_agent(clean_state)
        assert result["news"] == []
        assert len(result["errors"]) == 1

    @patch("agents.news_agent.scrape_news")
    def test_logs_error_on_failure(self, mock_scrape, clean_state):
        mock_scrape.side_effect = Exception("Timeout")
        result = news_agent(clean_state)
        assert any("news_agent" in e for e in result["errors"])


# ── sec_agent tests ───────────────────────────────────────────────────────────

class TestSecAgent:
    @patch("agents.sec_agent.fetch_10k")
    def test_populates_sec_data_on_success(self, mock_fetch, clean_state):
        mock_fetch.return_value = {
            "ticker": "NVDA", "cik": "0001045810",
            "filed_date": "2024-03-01",
            "business_description": "GPU maker.",
            "risk_factors": "Competition risk.",
            "filing_url": "https://sec.gov", "error": None,
        }
        result = sec_agent(clean_state)
        assert result["sec_data"] is not None
        assert result["sec_data"]["ticker"] == "NVDA"

    @patch("agents.sec_agent.fetch_10k")
    def test_sets_none_on_permanent_failure(self, mock_fetch, clean_state):
        mock_fetch.return_value = {
            "ticker": "SPY", "cik": None, "filed_date": None,
            "business_description": "", "risk_factors": "",
            "filing_url": "", "error": "No 10-K filing found for SPY",
        }
        result = sec_agent(clean_state)
        assert result["sec_data"] is None
        assert len(result["errors"]) == 1

    @patch("agents.sec_agent.fetch_10k")
    def test_logs_trace_on_success(self, mock_fetch, clean_state):
        mock_fetch.return_value = {
            "ticker": "NVDA", "cik": "001", "filed_date": "2024-01-01",
            "business_description": "...", "risk_factors": "...",
            "filing_url": "", "error": None,
        }
        result = sec_agent(clean_state)
        assert any("sec_agent" in t for t in result["agent_trace"])


# ── price_agent tests ─────────────────────────────────────────────────────────

class TestPriceAgent:
    @patch("agents.price_agent.get_price_history")
    def test_populates_price_data_on_success(self, mock_price, clean_state):
        mock_price.return_value = {
            "ticker": "NVDA", "current_price": 875.0, "currency": "USD",
            "return_30d": 10.0, "return_90d": 35.0,
            "high_52w": 950.0, "low_52w": 400.0,
            "avg_volume": 40_000_000, "price_series": [],
            "company_name": "NVIDIA", "sector": "Tech",
            "industry": "Semiconductors", "market_cap": "$2T", "error": None,
        }
        result = price_agent(clean_state)
        assert result["price_data"] is not None
        assert result["price_data"]["current_price"] == 875.0

    @patch("agents.price_agent.get_price_history")
    def test_sets_none_on_failure(self, mock_price, clean_state):
        mock_price.return_value = {"error": "Invalid ticker", "ticker": "???",
                                   "current_price": None, "currency": "USD",
                                   "return_30d": None, "return_90d": None,
                                   "high_52w": None, "low_52w": None,
                                   "avg_volume": None, "price_series": [],
                                   "company_name": "", "sector": "",
                                   "industry": "", "market_cap": None}
        result = price_agent(clean_state)
        assert result["price_data"] is None
        assert len(result["errors"]) == 1


# ── sentiment_agent tests ─────────────────────────────────────────────────────

class TestSentimentAgent:
    @patch("agents.sentiment_agent.score_sentiment_batch")
    def test_scores_news_headlines(self, mock_batch, state_with_news):
        mock_batch.return_value = [
            {"label": "positive", "confidence": 0.9, "scores": {"positive": 0.9, "negative": 0.05, "neutral": 0.05}, "signal": "Bullish", "error": None},
            {"aggregate": {"signal": "Bullish", "confidence": 0.88, "scores": {"positive": 0.88, "negative": 0.06, "neutral": 0.06}, "sample_size": 2}},
        ]
        result = sentiment_agent(state_with_news)
        assert result["sentiment"] is not None
        assert result["sentiment"]["news_sentiment"] is not None

    @patch("agents.sentiment_agent.score_sentiment_batch")
    @patch("agents.sentiment_agent.score_sentiment")
    def test_scores_both_sources(self, mock_score, mock_batch, state_with_news):
        state_with_news["sec_data"] = {
            "risk_factors": "Competition risk may impact revenue. " * 5,
            "error": None,
        }
        mock_batch.return_value = [
            {"label": "positive", "confidence": 0.9, "scores": {}, "signal": "Bullish", "error": None},
            {"aggregate": {"signal": "Bullish", "confidence": 0.88, "scores": {"positive": 0.88, "negative": 0.06, "neutral": 0.06}, "sample_size": 1}},
        ]
        mock_score.return_value = {
            "label": "negative", "confidence": 0.75,
            "scores": {"positive": 0.1, "negative": 0.75, "neutral": 0.15},
            "signal": "Bearish", "error": None,
        }
        result = sentiment_agent(state_with_news)
        assert result["sentiment"]["sources_scored"] == 2

    def test_handles_no_data_gracefully(self, clean_state):
        result = sentiment_agent(clean_state)
        assert result["sentiment"] is not None
        assert result["sentiment"]["overall_signal"] == "Neutral"


# ── orchestrator routing tests ────────────────────────────────────────────────

class TestRouting:
    def test_routes_to_sentiment_when_no_errors(self, clean_state):
        route = route_after_agents(clean_state)
        assert route == "sentiment_agent"

    def test_routes_to_retry_on_transient_error_within_budget(self, clean_state):
        clean_state["errors"] = ["news_agent failed after retries: Network error"]
        clean_state["retry_count"] = 0
        route = route_after_agents(clean_state)
        assert route == "retry_node"

    def test_routes_to_sentiment_when_retry_budget_exhausted(self, clean_state):
        clean_state["errors"] = ["news_agent failed after retries: Network error"]
        clean_state["retry_count"] = MAX_RETRIES
        route = route_after_agents(clean_state)
        assert route == "sentiment_agent"

    def test_routes_to_sentiment_on_permanent_error(self, clean_state):
        clean_state["errors"] = ["sec_agent: No 10-K filing found for SPY"]
        clean_state["retry_count"] = 0
        route = route_after_agents(clean_state)
        assert route == "sentiment_agent"


class TestRetryNode:
    def test_increments_retry_count(self, clean_state):
        clean_state["retry_count"] = 0
        result = retry_node(clean_state)
        assert result["retry_count"] == 1

    def test_clears_transient_errors(self, clean_state):
        clean_state["errors"] = [
            "news_agent failed after retries: Network timeout",
            "sec_agent: No 10-K found",   # permanent — should be kept
        ]
        result = retry_node(clean_state)
        assert len(result["errors"]) == 1
        assert "No 10-K found" in result["errors"][0]

    def test_logs_retry_to_trace(self, clean_state):
        result = retry_node(clean_state)
        assert any("retry" in t for t in result["agent_trace"])