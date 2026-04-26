# tests/test_finance.py
"""
Unit tests for tools/finance.py.
yfinance is mocked — no real network calls made.
"""

import pytest
from unittest.mock import patch, MagicMock
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from tools.finance import get_price_history, _format_market_cap


def _make_mock_history(n_days: int = 100) -> pd.DataFrame:
    """Create a realistic mock price history DataFrame."""
    dates = pd.date_range(end=datetime.today(), periods=n_days, freq="B", tz="America/New_York")
    n = len(dates)  # actual length may differ from n_days due to calendar
    closes = np.linspace(400, 500, n) + np.random.normal(0, 5, n)
    volumes = np.random.randint(20_000_000, 60_000_000, n)

    return pd.DataFrame({
        "Open": closes - 2,
        "High": closes + 5,
        "Low": closes - 5,
        "Close": closes,
        "Volume": volumes,
    }, index=dates)


def _make_mock_ticker(history_df: pd.DataFrame, info: dict = None):
    """Create a mock yfinance Ticker object."""
    mock = MagicMock()
    mock.history.return_value = history_df
    mock.info = info or {
        "longName": "NVIDIA Corporation",
        "sector": "Technology",
        "industry": "Semiconductors",
        "currency": "USD",
        "marketCap": 3_000_000_000_000,
    }
    return mock


class TestGetPriceHistory:
    @patch("tools.finance.yf.Ticker")
    def test_returns_correct_structure(self, mock_ticker_cls):
        mock_ticker_cls.return_value = _make_mock_ticker(_make_mock_history(100))
        result = get_price_history("NVDA")

        required_keys = {
            "ticker", "current_price", "currency",
            "return_30d", "return_90d", "high_52w", "low_52w",
            "avg_volume", "price_series", "company_name",
            "sector", "industry", "market_cap", "error",
        }
        assert required_keys.issubset(result.keys())

    @patch("tools.finance.yf.Ticker")
    def test_ticker_is_uppercased(self, mock_ticker_cls):
        mock_ticker_cls.return_value = _make_mock_ticker(_make_mock_history(100))
        result = get_price_history("nvda")
        assert result["ticker"] == "NVDA"

    @patch("tools.finance.yf.Ticker")
    def test_computes_returns_correctly(self, mock_ticker_cls):
        # Flat price history: easy to verify return math
        dates = pd.date_range(end=datetime.today(), periods=100, freq="B", tz="America/New_York")
        n = len(dates)
        closes = np.linspace(100, 110, n)
        hist = pd.DataFrame({
            "Open": closes, "High": closes + 1,
            "Low": closes - 1, "Close": closes, "Volume": [1_000_000] * n,
        }, index=dates)

        mock_ticker_cls.return_value = _make_mock_ticker(hist)
        result = get_price_history("TEST")

        assert result["return_30d"] is not None
        assert result["return_90d"] is not None
        # 30d return should be positive (price increased)
        assert result["return_30d"] > 0
        assert result["return_90d"] > 0

    @patch("tools.finance.yf.Ticker")
    def test_price_series_has_required_fields(self, mock_ticker_cls):
        mock_ticker_cls.return_value = _make_mock_ticker(_make_mock_history(100))
        result = get_price_history("NVDA", days=90)

        assert len(result["price_series"]) > 0
        for entry in result["price_series"]:
            assert "date" in entry
            assert "close" in entry
            assert "volume" in entry

    @patch("tools.finance.yf.Ticker")
    def test_returns_error_when_no_data(self, mock_ticker_cls):
        mock = MagicMock()
        mock.history.return_value = pd.DataFrame()  # empty
        mock.info = {}
        mock_ticker_cls.return_value = mock

        result = get_price_history("INVALID")
        assert result["error"] is not None

    @patch("tools.finance.yf.Ticker")
    def test_returns_error_on_exception(self, mock_ticker_cls):
        mock_ticker_cls.side_effect = Exception("Network timeout")
        result = get_price_history("NVDA")
        assert result["error"] is not None

    @patch("tools.finance.yf.Ticker")
    def test_populates_company_metadata(self, mock_ticker_cls):
        mock_ticker_cls.return_value = _make_mock_ticker(_make_mock_history(100))
        result = get_price_history("NVDA")

        assert result["company_name"] == "NVIDIA Corporation"
        assert result["sector"] == "Technology"
        assert result["industry"] == "Semiconductors"
        assert result["market_cap"] is not None


class TestFormatMarketCap:
    def test_formats_trillions(self):
        assert "T" in _format_market_cap(3_000_000_000_000)

    def test_formats_billions(self):
        assert "B" in _format_market_cap(500_000_000_000)

    def test_formats_millions(self):
        assert "M" in _format_market_cap(500_000_000)

    def test_starts_with_dollar_sign(self):
        assert _format_market_cap(1_000_000_000).startswith("$")
