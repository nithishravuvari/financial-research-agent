# api/main.py
"""
FastAPI application exposing the research pipeline as an API.

Endpoints:
  GET  /              — health check
  POST /research      — run full pipeline, return brief as JSON
  POST /research/stream — stream agent progress as Server-Sent Events (SSE)

Run locally:
  uvicorn api.main:app --reload --port 8000
"""

import json
import os
import asyncio
import time
from dotenv import load_dotenv

load_dotenv(
    dotenv_path=os.path.join(os.path.dirname(__file__), "..", ".env"),
    override=True,
    encoding="utf-8-sig",
)

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from api.models import ResearchRequest, ResearchResponse, ErrorResponse
from agents.state import initial_state
from agents.news_agent import news_agent
from agents.sec_agent import sec_agent
from agents.price_agent import price_agent
from agents.sentiment_agent import sentiment_agent
from agents.synthesis_agent import synthesis_agent

app = FastAPI(
    title="Financial Research Agent",
    description="Multi-agent pipeline that generates investment briefs for any stock ticker.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Health check ──────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"status": "ok", "service": "Financial Research Agent"}


# ── POST /research — full pipeline, returns complete brief as JSON ────────────

@app.post(
    "/research",
    response_model=ResearchResponse,
    responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
)
def run_research(request: ResearchRequest):
    """
    Run the full multi-agent research pipeline for a ticker.
    Returns a structured investment brief as JSON.
    Takes ~20-30 seconds depending on API latency.
    """
    ticker = request.ticker.upper().strip()

    if not ticker.isalpha():
        raise HTTPException(
            status_code=400,
            detail=f"Invalid ticker '{ticker}' — must contain only letters."
        )

    try:
        # Run pipeline sequentially (same as orchestrator but direct for the API)
        state = initial_state(ticker)
        state = news_agent(state)
        state = sec_agent(state)
        state = price_agent(state)
        state = sentiment_agent(state)
        state = synthesis_agent(state)

        if not state["brief"]:
            raise HTTPException(
                status_code=500,
                detail=f"Pipeline completed but failed to generate brief. Errors: {state['errors']}"
            )

        brief_data = json.loads(state["brief"])
        brief_data["errors"] = state.get("errors", [])
        return ResearchResponse(**brief_data)

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── POST /research/stream — SSE streaming endpoint ───────────────────────────

@app.post("/research/stream")
def stream_research(request: ResearchRequest):
    """
    Stream agent progress as Server-Sent Events.

    Each event is a JSON object:
      { "type": "progress", "agent": "news_agent", "message": "...", "elapsed": 1.2 }
      { "type": "complete", "brief": { ... } }
      { "type": "error",    "message": "..." }

    The client receives updates in real time as each agent completes.
    """
    ticker = request.ticker.upper().strip()

    if not ticker.isalpha():
        raise HTTPException(
            status_code=400,
            detail=f"Invalid ticker '{ticker}'"
        )

    def event_stream():
        state = initial_state(ticker)

        def sse(data: dict) -> str:
            """Format a dict as an SSE message."""
            return f"data: {json.dumps(data)}\n\n"

        # Yield a start event
        yield sse({"type": "start", "ticker": ticker, "message": f"Starting research for {ticker}"})

        # Define agent pipeline with display names
        pipeline = [
            ("news_agent",      news_agent,      "Fetching recent news"),
            ("sec_agent",       sec_agent,       "Downloading SEC 10-K filing"),
            ("price_agent",     price_agent,     "Fetching price history"),
            ("sentiment_agent", sentiment_agent, "Scoring sentiment with FinBERT"),
            ("synthesis_agent", synthesis_agent, "Generating investment brief"),
        ]

        for agent_name, agent_fn, description in pipeline:
            yield sse({
                "type": "progress",
                "agent": agent_name,
                "status": "running",
                "message": description,
            })

            start = time.time()
            state = agent_fn(state)
            elapsed = round(time.time() - start, 2)

            # Find the latest trace entry for this agent
            trace_msg = next(
                (t for t in reversed(state["agent_trace"]) if agent_name in t),
                f"{agent_name}: {elapsed}s"
            )

            # Check if this agent failed
            agent_errors = [e for e in state["errors"] if agent_name in e]
            status = "failed" if agent_errors else "done"

            yield sse({
                "type": "progress",
                "agent": agent_name,
                "status": status,
                "message": trace_msg,
                "elapsed": elapsed,
            })

        # Final result
        if state["brief"]:
            brief_data = json.loads(state["brief"])
            brief_data["errors"] = state.get("errors", [])
            yield sse({"type": "complete", "brief": brief_data})
        else:
            yield sse({
                "type": "error",
                "message": f"Failed to generate brief. Errors: {state['errors']}"
            })

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",       # disable nginx buffering
            "Connection": "keep-alive",
        },
    )