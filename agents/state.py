# agents/state.py
"""
Shared state definition for the LangGraph research pipeline.

ResearchState is a TypedDict that flows through every node in the graph.
Every agent reads from it and writes back to it — it's the single source
of truth for what has been collected so far.

Key design decisions:
- All agent outputs are Optional — any agent can fail without crashing the graph.
- `errors` is a list so multiple agents can log failures independently.
- `retry_count` tracks per-run retries so the orchestrator knows when to give up.
- `agent_trace` records which agents ran and their latency — used in the final brief
  and valuable as an interview talking point about observability.
"""

from typing import TypedDict, Optional


class ResearchState(TypedDict):
    # --- Input ---
    ticker: str                          # e.g. "NVDA"

    # --- Agent outputs (all Optional — any can fail gracefully) ---
    news: Optional[list[dict]]           # from news_agent: list of article dicts
    sec_data: Optional[dict]             # from sec_agent: 10-K filing dict
    sentiment: Optional[dict]            # from sentiment_agent: scores + signal
    price_data: Optional[dict]           # from price_agent: price history + metrics

    # --- Control flow ---
    errors: list[str]                    # agents append errors here; orchestrator inspects
    retry_count: int                     # how many retries have been attempted this run

    # --- Output ---
    brief: Optional[str]                 # final investment brief from synthesis_agent

    # --- Observability ---
    agent_trace: list[str]               # e.g. ["news_agent: 1.2s", "sec_agent: failed"]


def initial_state(ticker: str) -> ResearchState:
    """
    Returns a clean initial state for a new research run.
    Always call this rather than constructing the dict manually.
    """
    return ResearchState(
        ticker=ticker.upper().strip(),
        news=None,
        sec_data=None,
        sentiment=None,
        price_data=None,
        errors=[],
        retry_count=0,
        brief=None,
        agent_trace=[],
    )