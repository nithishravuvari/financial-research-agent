# agents/news_agent.py
"""
News agent node for the LangGraph pipeline.

Wraps tools/scraper.py with:
  - Retry logic via tenacity (3 attempts, exponential backoff)
  - Timing instrumentation for agent_trace
  - Structured error logging into state["errors"]
  - Sentiment pre-scoring of headlines (passed to sentiment_agent as seed data)
"""

import time
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from agents.state import ResearchState
from tools.scraper import scrape_news


# Retry up to 3 times with exponential backoff: 1s, 2s, 4s
@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    retry=retry_if_exception_type(Exception),
    reraise=True,
)
def _scrape_with_retry(ticker: str) -> list[dict]:
    """Scrape news with automatic retry on any exception."""
    articles = scrape_news(ticker, max_articles=10)
    if not articles:
        raise ValueError(f"No articles returned for {ticker}")
    return articles


def news_agent(state: ResearchState) -> ResearchState:
    """
    LangGraph node: fetches recent news for the ticker.

    Reads:  state["ticker"]
    Writes: state["news"], state["errors"], state["agent_trace"]
    """
    ticker = state["ticker"]
    start = time.time()

    try:
        articles = _scrape_with_retry(ticker)
        elapsed = round(time.time() - start, 2)

        state["news"] = articles
        state["agent_trace"].append(f"news_agent: {elapsed}s — {len(articles)} articles")

    except Exception as e:
        elapsed = round(time.time() - start, 2)
        error_msg = f"news_agent failed after retries: {str(e)}"

        state["news"] = []   # empty list, not None — synthesis can handle no news
        state["errors"].append(error_msg)
        state["agent_trace"].append(f"news_agent: {elapsed}s — FAILED: {str(e)}")

    return state