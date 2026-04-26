# tools/scraper.py
"""
News scraping tool.
Primary source: NewsAPI (free tier, 100 req/day).
Fallback: Yahoo Finance RSS feed (no key required).
"""

import os
import re
import requests
from datetime import datetime, timedelta, timezone
from typing import Optional
from bs4 import BeautifulSoup
from dotenv import load_dotenv

load_dotenv()

NEWS_API_KEY = os.getenv("NEWS_API_KEY")
NEWSAPI_URL = "https://newsapi.org/v2/everything"
YAHOO_RSS_URL = "https://feeds.finance.yahoo.com/rss/2.0/headline"


def scrape_news(ticker: str, max_articles: int = 10) -> list[dict]:
    """
    Fetch recent news articles for a given stock ticker.

    Tries NewsAPI first (richer metadata), falls back to Yahoo Finance RSS.

    Args:
        ticker: Stock ticker symbol, e.g. "NVDA"
        max_articles: Maximum number of articles to return

    Returns:
        List of dicts with keys: title, description, url, published_at, source
    """
    articles = []

    if NEWS_API_KEY:
        articles = _fetch_from_newsapi(ticker, max_articles)

    if not articles:
        articles = _fetch_from_yahoo_rss(ticker, max_articles)

    return articles[:max_articles]


def _fetch_from_newsapi(ticker: str, max_articles: int) -> list[dict]:
    """Fetch articles from NewsAPI."""
    from_date = (datetime.now(timezone.utc) - timedelta(days=30)).strftime("%Y-%m-%d")

    try:
        resp = requests.get(
            NEWSAPI_URL,
            params={
                "q": ticker,
                "from": from_date,
                "sortBy": "relevancy",
                "language": "en",
                "pageSize": max_articles,
                "apiKey": NEWS_API_KEY,
            },
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()

        articles = []
        for a in data.get("articles", []):
            articles.append({
                "title": a.get("title", ""),
                "description": a.get("description", ""),
                "url": a.get("url", ""),
                "published_at": a.get("publishedAt", ""),
                "source": a.get("source", {}).get("name", "NewsAPI"),
            })
        return articles

    except Exception as e:
        print(f"[scraper] NewsAPI failed for {ticker}: {e}")
        return []


def _fetch_from_yahoo_rss(ticker: str, max_articles: int) -> list[dict]:
    """Fallback: scrape Yahoo Finance RSS feed."""
    try:
        resp = requests.get(
            YAHOO_RSS_URL,
            params={"s": ticker, "region": "US", "lang": "en-US"},
            timeout=10,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        resp.raise_for_status()

        soup = BeautifulSoup(resp.content, "xml")
        items = soup.find_all("item")[:max_articles]

        articles = []
        for item in items:
            title = item.find("title")
            description = item.find("description")
            link = item.find("link")
            pub_date = item.find("pubDate")

            # Strip HTML tags from description
            desc_text = ""
            if description and description.text:
                desc_text = re.sub(r"<[^>]+>", "", description.text).strip()

            articles.append({
                "title": title.text if title else "",
                "description": desc_text,
                "url": link.text if link else "",
                "published_at": pub_date.text if pub_date else "",
                "source": "Yahoo Finance",
            })
        return articles

    except Exception as e:
        print(f"[scraper] Yahoo RSS fallback failed for {ticker}: {e}")
        return []


if __name__ == "__main__":
    results = scrape_news("NVDA", max_articles=5)
    for a in results:
        print(f"[{a['source']}] {a['title']}")
        print(f"  {a['published_at']}")
        print()
