# api/models.py
"""
Pydantic models for the FastAPI request/response layer.
Kept separate from agents/synthesis_agent.py so the API
schema can evolve independently from the internal brief schema.
"""

from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime


class ResearchRequest(BaseModel):
    ticker: str = Field(
        ...,
        min_length=1,
        max_length=10,
        description="Stock ticker symbol, e.g. AAPL",
        examples=["AAPL", "NVDA", "MSFT"],
    )

    class Config:
        json_schema_extra = {
            "example": {"ticker": "AAPL"}
        }


class AgentStatus(BaseModel):
    agent: str
    status: str          # "running" | "done" | "failed"
    message: str
    elapsed_seconds: Optional[float] = None


class ResearchResponse(BaseModel):
    ticker: str
    company_name: str
    summary: str
    key_risks: list[str]
    sentiment_analysis: str
    price_context: str
    data_gaps: list[str] = []
    citations: list[dict] = []
    generated_at: str
    agent_trace: list[str]
    errors: list[str] = []


class ErrorResponse(BaseModel):
    error: str
    ticker: str