# agents/sec_agent.py
"""
SEC filing agent node for the LangGraph pipeline.

Wraps tools/edgar.py with:
  - Retry logic (3 attempts) — EDGAR occasionally returns 503s
  - Graceful handling of tickers with no 10-K (e.g. ETFs, foreign ADRs)
  - Timing instrumentation
"""

import time
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from agents.state import ResearchState
from tools.edgar import fetch_10k


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type(Exception),
    reraise=True,
)
def _fetch_10k_with_retry(ticker: str) -> dict:
    """Fetch 10-K with automatic retry on network errors."""
    result = fetch_10k(ticker)

    # fetch_10k returns errors inside the dict rather than raising —
    # we raise here so tenacity's retry logic kicks in for network errors,
    # but pass through "not found" errors (no point retrying those).
    if result.get("error"):
        error = result["error"]
        if any(keyword in error.lower() for keyword in ["could not resolve", "no 10-k"]):
            # Permanent failure — don't retry
            return result
        # Transient failure (network, timeout) — raise to trigger retry
        raise ConnectionError(error)

    return result


def sec_agent(state: ResearchState) -> ResearchState:
    """
    LangGraph node: fetches the latest 10-K filing for the ticker.

    Reads:  state["ticker"]
    Writes: state["sec_data"], state["errors"], state["agent_trace"]
    """
    ticker = state["ticker"]
    start = time.time()

    try:
        result = _fetch_10k_with_retry(ticker)
        elapsed = round(time.time() - start, 2)

        if result.get("error"):
            # Permanent failure (e.g. no 10-K for this ticker — ETF, foreign stock)
            state["sec_data"] = None
            state["errors"].append(f"sec_agent: {result['error']}")
            state["agent_trace"].append(f"sec_agent: {elapsed}s — no filing found")
        else:
            state["sec_data"] = result
            state["agent_trace"].append(
                f"sec_agent: {elapsed}s — filed {result.get('filed_date', 'unknown date')}"
            )

    except Exception as e:
        elapsed = round(time.time() - start, 2)
        state["sec_data"] = None
        state["errors"].append(f"sec_agent failed after retries: {str(e)}")
        state["agent_trace"].append(f"sec_agent: {elapsed}s — FAILED: {str(e)}")

    return state