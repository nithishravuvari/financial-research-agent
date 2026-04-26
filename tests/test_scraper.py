# tests/test_scraper.py
"""
Unit tests for tools/scraper.py.
HTTP calls are mocked — no real network required.
"""

import pytest
import responses as rsps_lib
from unittest.mock import patch
from tools.scraper import scrape_news, _fetch_from_newsapi, _fetch_from_yahoo_rss


MOCK_NEWSAPI_RESPONSE = {
    "status": "ok",
    "totalResults": 2,
    "articles": [
        {
            "title": "NVDA hits all-time high",
            "description": "Nvidia shares surged after earnings beat.",
            "url": "https://example.com/nvda-ath",
            "publishedAt": "2025-09-01T10:00:00Z",
            "source": {"name": "Reuters"},
        },
        {
            "title": "Nvidia expands AI chip lineup",
            "description": "New Blackwell architecture announced.",
            "url": "https://example.com/nvda-blackwell",
            "publishedAt": "2025-08-28T08:30:00Z",
            "source": {"name": "Bloomberg"},
        },
    ],
}

MOCK_YAHOO_RSS = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Yahoo Finance - NVDA</title>
    <item>
      <title>NVDA quarterly results exceed expectations</title>
      <description>Nvidia reported strong growth in data center revenue.</description>
      <link>https://finance.yahoo.com/nvda-results</link>
      <pubDate>Mon, 01 Sep 2025 10:00:00 GMT</pubDate>
    </item>
    <item>
      <title>AI demand drives Nvidia growth</title>
      <description>Continued demand for H100 GPUs supports outlook.</description>
      <link>https://finance.yahoo.com/nvda-ai</link>
      <pubDate>Sun, 31 Aug 2025 09:00:00 GMT</pubDate>
    </item>
  </channel>
</rss>"""


class TestScrapeNews:
    """Tests for the main scrape_news() function."""

    @patch("tools.scraper.NEWS_API_KEY", "fake-key-123")
    @rsps_lib.activate
    def test_returns_articles_from_newsapi(self):
        rsps_lib.add(
            rsps_lib.GET,
            "https://newsapi.org/v2/everything",
            json=MOCK_NEWSAPI_RESPONSE,
            status=200,
        )
        articles = scrape_news("NVDA", max_articles=5)

        assert isinstance(articles, list)
        assert len(articles) == 2
        assert articles[0]["title"] == "NVDA hits all-time high"
        assert articles[0]["source"] == "Reuters"
        assert "url" in articles[0]
        assert "published_at" in articles[0]

    @patch("tools.scraper.NEWS_API_KEY", None)
    @rsps_lib.activate
    def test_falls_back_to_yahoo_when_no_api_key(self):
        rsps_lib.add(
            rsps_lib.GET,
            "https://feeds.finance.yahoo.com/rss/2.0/headline",
            body=MOCK_YAHOO_RSS,
            status=200,
            content_type="application/rss+xml",
        )
        articles = scrape_news("NVDA", max_articles=5)

        assert isinstance(articles, list)
        assert len(articles) == 2
        assert articles[0]["source"] == "Yahoo Finance"

    @patch("tools.scraper.NEWS_API_KEY", "fake-key-123")
    @rsps_lib.activate
    def test_falls_back_to_yahoo_when_newsapi_fails(self):
        rsps_lib.add(
            rsps_lib.GET,
            "https://newsapi.org/v2/everything",
            status=401,
        )
        rsps_lib.add(
            rsps_lib.GET,
            "https://feeds.finance.yahoo.com/rss/2.0/headline",
            body=MOCK_YAHOO_RSS,
            status=200,
            content_type="application/rss+xml",
        )
        articles = scrape_news("NVDA")

        assert isinstance(articles, list)
        assert len(articles) > 0

    @patch("tools.scraper.NEWS_API_KEY", "fake-key-123")
    @rsps_lib.activate
    def test_respects_max_articles_limit(self):
        rsps_lib.add(
            rsps_lib.GET,
            "https://newsapi.org/v2/everything",
            json=MOCK_NEWSAPI_RESPONSE,
            status=200,
        )
        articles = scrape_news("NVDA", max_articles=1)

        assert len(articles) == 1

    @patch("tools.scraper.NEWS_API_KEY", None)
    @rsps_lib.activate
    def test_returns_empty_list_when_all_sources_fail(self):
        rsps_lib.add(
            rsps_lib.GET,
            "https://feeds.finance.yahoo.com/rss/2.0/headline",
            status=500,
        )
        articles = scrape_news("NVDA")

        assert articles == []

    @patch("tools.scraper.NEWS_API_KEY", "fake-key-123")
    @rsps_lib.activate
    def test_article_has_required_keys(self):
        rsps_lib.add(
            rsps_lib.GET,
            "https://newsapi.org/v2/everything",
            json=MOCK_NEWSAPI_RESPONSE,
            status=200,
        )
        articles = scrape_news("NVDA")

        required_keys = {"title", "description", "url", "published_at", "source"}
        for article in articles:
            assert required_keys.issubset(article.keys()), \
                f"Article missing keys: {required_keys - article.keys()}"
