# agents/price_agent.py
"""
Price agent node for the LangGraph pipeline.
Wraps tools/finance.py with retry and error handling.
"""

import time
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from agents.state import ResearchState
from tools.finance import get_price_history


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=6),
    retry=retry_if_exception_type(Exception),
    reraise=True,
)
def _fetch_price_with_retry(ticker: str) -> dict:
    """Fetch price history with retry. Raises if result contains an error."""
    result = get_price_history(ticker, days=90)
    if result.get("error"):
        raise ConnectionError(result["error"])
    return result


def price_agent(state: ResearchState) -> ResearchState:
    """
    LangGraph node: fetches price history and return metrics.

    Reads:  state["ticker"]
    Writes: state["price_data"], state["errors"], state["agent_trace"]
    """
    ticker = state["ticker"]
    start = time.time()

    try:
        result = _fetch_price_with_retry(ticker)
        elapsed = round(time.time() - start, 2)

        state["price_data"] = result
        state["agent_trace"].append(
            f"price_agent: {elapsed}s — "
            f"${result['current_price']} | "
            f"30d: {result['return_30d']}% | "
            f"90d: {result['return_90d']}%"
        )

    except Exception as e:
        elapsed = round(time.time() - start, 2)
        state["price_data"] = None
        state["errors"].append(f"price_agent failed after retries: {str(e)}")
        state["agent_trace"].append(f"price_agent: {elapsed}s — FAILED: {str(e)}")

    return state