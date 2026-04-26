# agents/orchestrator.py
"""
Orchestrator — the LangGraph StateGraph that wires all agents together.

Graph structure:
  START
    → [news_agent, sec_agent, price_agent]  (run in sequence, failures logged not raised)
    → sentiment_agent                        (depends on news + sec output)
    → should_retry?
        → retry_node  (if retryable errors exist and retry budget remains)
        → synthesis_agent  (if no retryable errors, or budget exhausted)
    → END

Key design:
  - Agents run sequentially to keep the implementation simple and debuggable.
    (Parallel execution via asyncio is a straightforward upgrade for Week 4.)
  - Retry logic is graph-level: the orchestrator inspects state["errors"] after
    all agents run and decides whether to re-run failed agents — not just retry
    individual HTTP calls (tenacity handles that inside each agent).
  - The graph will always reach synthesis_agent and produce *some* output,
    even if every data source failed.
"""

import os
from dotenv import load_dotenv
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", ".env"), override=True, encoding="utf-8-sig")

from langgraph.graph import StateGraph, END

from agents.state import ResearchState, initial_state
from agents.news_agent import news_agent
from agents.sec_agent import sec_agent
from agents.price_agent import price_agent
from agents.sentiment_agent import sentiment_agent
from agents.synthesis_agent import synthesis_agent


# ── Retry configuration ───────────────────────────────────────────────────────

MAX_RETRIES = 1          # how many full graph-level retries to allow
RETRY_ERROR_KEYWORDS = [ # only retry on transient errors, not permanent ones
    "failed after retries",
    "network",
    "timeout",
    "connection",
    "503",
    "502",
]


# ── Node: retry coordinator ───────────────────────────────────────────────────

def retry_node(state: ResearchState) -> ResearchState:
    """
    Clears transient errors and increments retry_count so the graph
    loops back through the failed agents.
    Only clears errors that match RETRY_ERROR_KEYWORDS — permanent
    failures (e.g. 'no 10-K found') are preserved.
    """
    persistent_errors = [
        e for e in state["errors"]
        if not any(kw in e.lower() for kw in RETRY_ERROR_KEYWORDS)
    ]
    state["errors"] = persistent_errors
    state["retry_count"] += 1
    state["agent_trace"].append(
        f"orchestrator: retry #{state['retry_count']} — cleared transient errors"
    )
    return state


# ── Conditional edge: should we retry or synthesize? ─────────────────────────

def route_after_agents(state: ResearchState) -> str:
    """
    Conditional edge function — called after all data agents complete.
    Returns the name of the next node to run.

    Logic:
      - If there are transient errors AND we haven't hit MAX_RETRIES → retry
      - Otherwise → synthesize with whatever data we have
    """
    has_transient_errors = any(
        any(kw in e.lower() for kw in RETRY_ERROR_KEYWORDS)
        for e in state["errors"]
    )
    under_retry_budget = state["retry_count"] < MAX_RETRIES

    if has_transient_errors and under_retry_budget:
        return "retry_node"
    return "sentiment_agent"


# ── Graph definition ──────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    """
    Constructs and compiles the research pipeline StateGraph.

    Returns a compiled graph ready to invoke with an initial state.
    """
    graph = StateGraph(ResearchState)

    # Register all nodes
    graph.add_node("news_agent",       news_agent)
    graph.add_node("sec_agent",        sec_agent)
    graph.add_node("price_agent",      price_agent)
    graph.add_node("retry_node",       retry_node)
    graph.add_node("sentiment_agent",  sentiment_agent)
    graph.add_node("synthesis_agent",  synthesis_agent)

    # Entry point → data collection agents run sequentially
    graph.set_entry_point("news_agent")
    graph.add_edge("news_agent",  "sec_agent")
    graph.add_edge("sec_agent",   "price_agent")

    # After all data agents: conditional branch — retry or proceed
    graph.add_conditional_edges(
        "price_agent",
        route_after_agents,
        {
            "retry_node":      "retry_node",
            "sentiment_agent": "sentiment_agent",
        }
    )

    # Retry loops back to the start of data collection
    graph.add_edge("retry_node", "news_agent")

    # Sentiment → synthesis → end
    graph.add_edge("sentiment_agent", "synthesis_agent")
    graph.add_edge("synthesis_agent", END)

    return graph.compile()


# ── Public entry point ────────────────────────────────────────────────────────

def run_research(ticker: str) -> ResearchState:
    """
    Run the full research pipeline for a ticker symbol.

    Args:
        ticker: Stock ticker, e.g. "NVDA"

    Returns:
        Final ResearchState with brief, agent_trace, and any errors.
    """
    graph = build_graph()
    state = initial_state(ticker)
    result = graph.invoke(state)
    return result


if __name__ == "__main__":
    import json

    result = run_research("AAPL")

    print("\n=== Agent Trace ===")
    for step in result["agent_trace"]:
        print(f"  {step}")

    print("\n=== Errors ===")
    for err in result["errors"]:
        print(f"  {err}")

    if result["brief"]:
        brief = json.loads(result["brief"])
        print(f"\n=== Brief: {brief['ticker']} — {brief['company_name']} ===")
        print(f"Summary: {brief['summary']}")
        print(f"\nSentiment: {brief['sentiment_analysis']}")
        print(f"\nPrice: {brief['price_context']}")
        print("\nKey Risks:")
        for r in brief["key_risks"]:
            print(f"  • {r}")