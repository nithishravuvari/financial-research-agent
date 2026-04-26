# tests/test_edgar.py
"""
Unit tests for tools/edgar.py.
All HTTP calls mocked — SEC EDGAR not hit during tests.
"""

import json
import pytest
import responses as rsps_lib
from tools.edgar import fetch_10k, _get_cik, _extract_section


MOCK_COMPANY_TICKERS = {
    "0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."},
    "1": {"cik_str": 1045810, "ticker": "NVDA", "title": "NVIDIA Corp"},
    "2": {"cik_str": 789019, "ticker": "MSFT", "title": "Microsoft Corp"},
}

MOCK_SUBMISSIONS = {
    "cik": "0000320193",
    "name": "Apple Inc.",
    "filings": {
        "recent": {
            "form": ["10-K", "10-Q", "8-K"],
            "filingDate": ["2024-11-01", "2024-08-05", "2024-07-15"],
            "accessionNumber": ["0000320193-24-000123", "0000320193-24-000099", "0000320193-24-000050"],
            "primaryDocument": ["aapl-20240928.htm", "aapl-10q.htm", "aapl-8k.htm"],
        }
    },
}

MOCK_FILING_TEXT = """
PART I

Item 1. Business

Apple Inc. designs, manufactures, and markets smartphones, personal computers,
tablets, wearables, and accessories worldwide. The Company sells its products
directly to consumers and enterprises through its retail stores, online stores,
and direct sales force.

Item 1A. Risk Factors

The following risk factors may adversely affect our business, results of
operations, financial condition, and the trading price of our common stock.
Macroeconomic conditions could have an adverse impact on our business.
Fluctuations in foreign currency exchange rates could result in lower revenue.
Competition in each of our product markets is intense and subject to rapid change.

Item 1B. Unresolved Staff Comments

None.
"""


class TestGetCik:
    @rsps_lib.activate
    def test_resolves_known_ticker(self):
        rsps_lib.add(
            rsps_lib.GET,
            "https://www.sec.gov/files/company_tickers.json",
            json=MOCK_COMPANY_TICKERS,
            status=200,
        )
        cik = _get_cik("AAPL")
        assert cik == "0000320193"

    @rsps_lib.activate
    def test_returns_none_for_unknown_ticker(self):
        rsps_lib.add(
            rsps_lib.GET,
            "https://www.sec.gov/files/company_tickers.json",
            json=MOCK_COMPANY_TICKERS,
            status=200,
        )
        cik = _get_cik("FAKEXYZ")
        assert cik is None

    @rsps_lib.activate
    def test_cik_is_zero_padded_to_10_digits(self):
        rsps_lib.add(
            rsps_lib.GET,
            "https://www.sec.gov/files/company_tickers.json",
            json=MOCK_COMPANY_TICKERS,
            status=200,
        )
        cik = _get_cik("AAPL")
        assert len(cik) == 10
        assert cik.startswith("0")

    @rsps_lib.activate
    def test_returns_none_on_network_error(self):
        rsps_lib.add(
            rsps_lib.GET,
            "https://www.sec.gov/files/company_tickers.json",
            status=503,
        )
        cik = _get_cik("AAPL")
        assert cik is None


class TestExtractSection:
    def test_extracts_risk_factors(self):
        result = _extract_section(MOCK_FILING_TEXT, section="item1a")
        assert "risk factors" in result.lower() or "macroeconomic" in result.lower()
        assert len(result) > 0

    def test_extracts_business_description(self):
        result = _extract_section(MOCK_FILING_TEXT, section="item1")
        assert len(result) > 0

    def test_caps_at_3000_chars(self):
        long_text = "Item 1A. Risk Factors\n" + ("risk " * 2000)
        result = _extract_section(long_text, section="item1a")
        assert len(result) <= 3000

    def test_returns_empty_string_when_section_not_found(self):
        result = _extract_section("This text has no sections.", section="item1a")
        assert result == ""


class TestFetch10K:
    @rsps_lib.activate
    def test_returns_error_for_unknown_ticker(self):
        rsps_lib.add(
            rsps_lib.GET,
            "https://www.sec.gov/files/company_tickers.json",
            json=MOCK_COMPANY_TICKERS,
            status=200,
        )
        result = fetch_10k("FAKEXYZ")
        assert result["error"] is not None
        assert result["ticker"] == "FAKEXYZ"

    @rsps_lib.activate
    def test_returns_correct_structure(self):
        rsps_lib.add(
            rsps_lib.GET,
            "https://www.sec.gov/files/company_tickers.json",
            json=MOCK_COMPANY_TICKERS,
            status=200,
        )
        rsps_lib.add(
            rsps_lib.GET,
            "https://data.sec.gov/submissions/CIK0000320193.json",
            json=MOCK_SUBMISSIONS,
            status=200,
        )
        rsps_lib.add(
            rsps_lib.GET,
            "https://www.sec.gov/Archives/edgar/data/320193/000032019324000123/aapl-20240928.htm",
            body=MOCK_FILING_TEXT,
            status=200,
            content_type="text/html",
        )
        result = fetch_10k("AAPL")

        required_keys = {"ticker", "cik", "filed_date", "business_description",
                         "risk_factors", "filing_url", "error"}
        assert required_keys.issubset(result.keys())
        assert result["ticker"] == "AAPL"
        assert result["cik"] == "0000320193"
        assert result["filed_date"] == "2024-11-01"
        assert result["error"] is None
