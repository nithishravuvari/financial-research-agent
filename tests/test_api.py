# tests/test_api.py
"""
Tests for the FastAPI endpoints.
All agent functions are mocked — no real API calls made.
Uses FastAPI's TestClient for synchronous testing.
"""

import json
import pytest
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)

# ── Mock data ─────────────────────────────────────────────────────────────────

MOCK_BRIEF = json.dumps({
    "ticker": "AAPL",
    "company_name": "Apple Inc.",
    "summary": "Apple is a leading technology company.",
    "key_risks": ["Competition risk", "Supply chain risk"],
    "sentiment_analysis": "Neutral sentiment at 73% confidence.",
    "price_context": "Stock at $271, up 8% in 30 days.",
    "data_gaps": [],
    "citations": [],
    "generated_at": "2025-09-01T10:00:00Z",
    "agent_trace": [
        "news_agent: 1.0s — 10 articles",
        "sec_agent: 3.0s — filed 2024-11-01",
        "price_agent: 1.0s — $271.06",
        "sentiment_agent: 11.0s — Neutral",
        "synthesis_agent: 9.0s — brief generated",
    ],
})


def _make_mock_state(ticker="AAPL", with_brief=True, with_errors=False):
    """Build a realistic mock ResearchState."""
    return {
        "ticker": ticker,
        "news": [{"title": f"{ticker} beats earnings", "description": "Strong results.",
                  "url": "https://example.com", "published_at": "2025-09-01", "source": "Reuters"}],
        "sec_data": {"ticker": ticker, "cik": "0000320193", "filed_date": "2024-11-01",
                     "business_description": "Tech company.", "risk_factors": "Competition risk.",
                     "filing_url": "https://sec.gov", "error": None},
        "price_data": {"ticker": ticker, "current_price": 271.06, "currency": "USD",
                       "return_30d": 8.37, "return_90d": -1.02, "high_52w": 285.92,
                       "low_52w": 164.08, "avg_volume": 55_000_000, "price_series": [],
                       "company_name": "Apple Inc.", "sector": "Technology",
                       "industry": "Consumer Electronics", "market_cap": "$3.98T", "error": None},
        "sentiment": {"overall_signal": "Neutral", "overall_confidence": 0.732,
                      "sources_scored": 1, "news_sentiment": {"signal": "Neutral", "confidence": 0.73, "scores": {}},
                      "sec_sentiment": None},
        "errors": ["sec_agent: something failed"] if with_errors else [],
        "retry_count": 0,
        "brief": MOCK_BRIEF if with_brief else None,
        "agent_trace": [
            "news_agent: 1.0s — 10 articles",
            "sec_agent: 3.0s — filed 2024-11-01",
            "price_agent: 1.0s — $271.06",
            "sentiment_agent: 11.0s — Neutral (1 sources)",
            "synthesis_agent: 9.0s — brief generated",
        ],
    }


def _mock_pipeline(ticker="AAPL", with_brief=True, with_errors=False):
    """Return a mock state after each agent call."""
    state = _make_mock_state(ticker, with_brief, with_errors)

    def agent_fn(s):
        s.update(state)
        return s

    return agent_fn


# ── Health check ──────────────────────────────────────────────────────────────

class TestHealthCheck:
    def test_root_returns_ok(self):
        response = client.get("/")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"

    def test_root_has_service_name(self):
        response = client.get("/")
        assert "service" in response.json()


# ── POST /research ────────────────────────────────────────────────────────────

class TestResearchEndpoint:
    @patch("api.main.news_agent")
    @patch("api.main.sec_agent")
    @patch("api.main.price_agent")
    @patch("api.main.sentiment_agent")
    @patch("api.main.synthesis_agent")
    def test_returns_200_with_valid_ticker(self, mock_synth, mock_sent, mock_price, mock_sec, mock_news):
        agent_fn = _mock_pipeline("AAPL")
        for m in [mock_news, mock_sec, mock_price, mock_sent, mock_synth]:
            m.side_effect = agent_fn

        response = client.post("/research", json={"ticker": "AAPL"})
        assert response.status_code == 200

    @patch("api.main.news_agent")
    @patch("api.main.sec_agent")
    @patch("api.main.price_agent")
    @patch("api.main.sentiment_agent")
    @patch("api.main.synthesis_agent")
    def test_response_has_required_fields(self, mock_synth, mock_sent, mock_price, mock_sec, mock_news):
        agent_fn = _mock_pipeline("AAPL")
        for m in [mock_news, mock_sec, mock_price, mock_sent, mock_synth]:
            m.side_effect = agent_fn

        response = client.post("/research", json={"ticker": "AAPL"})
        data = response.json()

        required = ["ticker", "company_name", "summary", "key_risks",
                    "sentiment_analysis", "price_context", "agent_trace"]
        for field in required:
            assert field in data, f"Missing field: {field}"

    @patch("api.main.news_agent")
    @patch("api.main.sec_agent")
    @patch("api.main.price_agent")
    @patch("api.main.sentiment_agent")
    @patch("api.main.synthesis_agent")
    def test_ticker_is_uppercased(self, mock_synth, mock_sent, mock_price, mock_sec, mock_news):
        agent_fn = _mock_pipeline("AAPL")
        for m in [mock_news, mock_sec, mock_price, mock_sent, mock_synth]:
            m.side_effect = agent_fn

        response = client.post("/research", json={"ticker": "aapl"})
        assert response.status_code == 200
        assert response.json()["ticker"] == "AAPL"

    def test_returns_400_for_numeric_ticker(self):
        response = client.post("/research", json={"ticker": "123"})
        assert response.status_code == 400

    def test_returns_422_for_missing_ticker(self):
        response = client.post("/research", json={})
        assert response.status_code == 422

    def test_returns_422_for_empty_ticker(self):
        response = client.post("/research", json={"ticker": ""})
        assert response.status_code == 422

    @patch("api.main.news_agent")
    @patch("api.main.sec_agent")
    @patch("api.main.price_agent")
    @patch("api.main.sentiment_agent")
    @patch("api.main.synthesis_agent")
    def test_returns_500_when_brief_not_generated(self, mock_synth, mock_sent, mock_price, mock_sec, mock_news):
        agent_fn = _mock_pipeline("AAPL", with_brief=False)
        for m in [mock_news, mock_sec, mock_price, mock_sent, mock_synth]:
            m.side_effect = agent_fn

        response = client.post("/research", json={"ticker": "AAPL"})
        assert response.status_code == 500

    @patch("api.main.news_agent")
    @patch("api.main.sec_agent")
    @patch("api.main.price_agent")
    @patch("api.main.sentiment_agent")
    @patch("api.main.synthesis_agent")
    def test_errors_included_in_response(self, mock_synth, mock_sent, mock_price, mock_sec, mock_news):
        agent_fn = _mock_pipeline("AAPL", with_brief=True, with_errors=True)
        for m in [mock_news, mock_sec, mock_price, mock_sent, mock_synth]:
            m.side_effect = agent_fn

        response = client.post("/research", json={"ticker": "AAPL"})
        assert response.status_code == 200
        assert len(response.json()["errors"]) > 0


# ── POST /research/stream ─────────────────────────────────────────────────────

class TestStreamEndpoint:
    @patch("api.main.news_agent")
    @patch("api.main.sec_agent")
    @patch("api.main.price_agent")
    @patch("api.main.sentiment_agent")
    @patch("api.main.synthesis_agent")
    def test_stream_returns_200(self, mock_synth, mock_sent, mock_price, mock_sec, mock_news):
        agent_fn = _mock_pipeline("AAPL")
        for m in [mock_news, mock_sec, mock_price, mock_sent, mock_synth]:
            m.side_effect = agent_fn

        response = client.post("/research/stream", json={"ticker": "AAPL"})
        assert response.status_code == 200

    @patch("api.main.news_agent")
    @patch("api.main.sec_agent")
    @patch("api.main.price_agent")
    @patch("api.main.sentiment_agent")
    @patch("api.main.synthesis_agent")
    def test_stream_content_type_is_sse(self, mock_synth, mock_sent, mock_price, mock_sec, mock_news):
        agent_fn = _mock_pipeline("AAPL")
        for m in [mock_news, mock_sec, mock_price, mock_sent, mock_synth]:
            m.side_effect = agent_fn

        response = client.post("/research/stream", json={"ticker": "AAPL"})
        assert "text/event-stream" in response.headers["content-type"]

    @patch("api.main.news_agent")
    @patch("api.main.sec_agent")
    @patch("api.main.price_agent")
    @patch("api.main.sentiment_agent")
    @patch("api.main.synthesis_agent")
    def test_stream_contains_progress_events(self, mock_synth, mock_sent, mock_price, mock_sec, mock_news):
        agent_fn = _mock_pipeline("AAPL")
        for m in [mock_news, mock_sec, mock_price, mock_sent, mock_synth]:
            m.side_effect = agent_fn

        response = client.post("/research/stream", json={"ticker": "AAPL"})
        raw = response.text

        # Parse all SSE events
        events = []
        for line in raw.split("\n"):
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))

        types = [e["type"] for e in events]
        assert "start" in types
        assert "progress" in types
        assert "complete" in types

    @patch("api.main.news_agent")
    @patch("api.main.sec_agent")
    @patch("api.main.price_agent")
    @patch("api.main.sentiment_agent")
    @patch("api.main.synthesis_agent")
    def test_stream_complete_event_has_brief(self, mock_synth, mock_sent, mock_price, mock_sec, mock_news):
        agent_fn = _mock_pipeline("AAPL")
        for m in [mock_news, mock_sec, mock_price, mock_sent, mock_synth]:
            m.side_effect = agent_fn

        response = client.post("/research/stream", json={"ticker": "AAPL"})
        events = [
            json.loads(line[6:])
            for line in response.text.split("\n")
            if line.startswith("data: ")
        ]
        complete = next((e for e in events if e["type"] == "complete"), None)
        assert complete is not None
        assert "brief" in complete
        assert complete["brief"]["ticker"] == "AAPL"

    def test_stream_returns_400_for_invalid_ticker(self):
        response = client.post("/research/stream", json={"ticker": "123"})
        assert response.status_code == 400