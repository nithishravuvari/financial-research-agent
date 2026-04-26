# agents/synthesis_agent.py
"""
Synthesis agent node for the LangGraph pipeline.

Takes all collected agent outputs and produces a structured investment brief
using GPT-4o-mini. Output is validated against a Pydantic schema — no raw
string blobs, no hallucinated fields.
"""

import os
import time
from datetime import datetime
from typing import Optional
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from openai import AzureOpenAI

from agents.state import ResearchState

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", ".env"), override=True, encoding="utf-8-sig")


# ── Pydantic output schema ────────────────────────────────────────────────────

class Citation(BaseModel):
    title: str
    url: Optional[str] = None
    source: str                  # e.g. "Yahoo Finance", "SEC EDGAR", "NewsAPI"


class InvestmentBrief(BaseModel):
    ticker: str
    company_name: str
    summary: str = Field(description="2-3 sentence executive summary")
    key_risks: list[str] = Field(description="3-5 bullet risks from SEC filing or news")
    sentiment_analysis: str = Field(description="1-2 sentences interpreting the sentiment signal")
    price_context: str = Field(description="1-2 sentences on recent price performance")
    data_gaps: list[str] = Field(description="Sources that failed or were unavailable", default=[])
    citations: list[Citation] = Field(default=[])
    generated_at: str
    agent_trace: list[str]


# ── Prompt builder ────────────────────────────────────────────────────────────

def _build_prompt(state: ResearchState) -> str:
    ticker = state["ticker"]
    sections = [f"You are a financial research analyst. Write a structured investment brief for {ticker}."]
    sections.append("Use ONLY the data provided below. Do not invent facts.\n")

    # Price data
    price = state.get("price_data") or {}
    if price:
        sections.append(f"""## Price Data
- Company: {price.get('company_name', ticker)}
- Sector: {price.get('sector', 'N/A')} | Industry: {price.get('industry', 'N/A')}
- Current Price: ${price.get('current_price', 'N/A')} {price.get('currency', 'USD')}
- Market Cap: {price.get('market_cap', 'N/A')}
- 30-day return: {price.get('return_30d', 'N/A')}%
- 90-day return: {price.get('return_90d', 'N/A')}%
- 52-week high/low: ${price.get('high_52w', 'N/A')} / ${price.get('low_52w', 'N/A')}
""")
    else:
        sections.append("## Price Data\nNot available.\n")

    # Sentiment
    sentiment = state.get("sentiment") or {}
    if sentiment:
        sections.append(f"""## Sentiment Analysis
- Overall signal: {sentiment.get('overall_signal', 'N/A')} (confidence: {sentiment.get('overall_confidence', 0):.1%})
- Sources scored: {sentiment.get('sources_scored', 0)}
- News sentiment: {sentiment.get('news_sentiment', {}).get('signal', 'N/A') if sentiment.get('news_sentiment') else 'N/A'}
- SEC filing sentiment: {sentiment.get('sec_sentiment', {}).get('signal', 'N/A') if sentiment.get('sec_sentiment') else 'N/A'}
""")
    else:
        sections.append("## Sentiment Analysis\nNot available.\n")

    # SEC data
    sec = state.get("sec_data") or {}
    if sec:
        sections.append(f"""## SEC 10-K Filing (filed: {sec.get('filed_date', 'N/A')})
### Business Description
{sec.get('business_description', 'Not available.')[:1500]}

### Risk Factors
{sec.get('risk_factors', 'Not available.')[:1500]}
""")
    else:
        sections.append("## SEC 10-K Filing\nNot available.\n")

    # News
    news = state.get("news") or []
    if news:
        news_text = "\n".join(
            f"- [{a.get('source', '')}] {a.get('title', '')} ({a.get('published_at', '')[:10]})"
            for a in news[:8]
        )
        sections.append(f"## Recent News\n{news_text}\n")
    else:
        sections.append("## Recent News\nNot available.\n")

    # Errors / data gaps
    errors = state.get("errors") or []
    if errors:
        sections.append(f"## Data Gaps\n" + "\n".join(f"- {e}" for e in errors) + "\n")

    sections.append("""## Output Format
Respond with a JSON object matching this exact schema (no markdown fences):
{
  "ticker": "...",
  "company_name": "...",
  "summary": "2-3 sentence executive summary",
  "key_risks": ["risk 1", "risk 2", "risk 3"],
  "sentiment_analysis": "1-2 sentences interpreting the sentiment signal",
  "price_context": "1-2 sentences on recent price performance",
  "data_gaps": ["any sources that were unavailable"],
  "citations": [{"title": "...", "url": "...", "source": "..."}]
}""")

    return "\n".join(sections)


# ── Agent node ────────────────────────────────────────────────────────────────

def synthesis_agent(state: ResearchState) -> ResearchState:
    """
    LangGraph node: synthesizes all agent outputs into a structured brief.

    Reads:  state["price_data"], state["sentiment"], state["sec_data"], state["news"]
    Writes: state["brief"], state["agent_trace"]
    """
    start = time.time()

    try:
        client = AzureOpenAI(
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview"),
        )
        prompt = _build_prompt(state)

        response = client.chat.completions.create(
            model=os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o-mini"),
            temperature=0,
            response_format={"type": "json_object"},
            messages=[{"role": "user", "content": prompt}],
        )

        raw_json = response.choices[0].message.content

        # Validate against Pydantic schema
        import json
        data = json.loads(raw_json)
        data["generated_at"] = datetime.utcnow().isoformat() + "Z"
        data["agent_trace"] = state.get("agent_trace", [])

        brief = InvestmentBrief(**data)
        elapsed = round(time.time() - start, 2)

        state["brief"] = brief.model_dump_json(indent=2)
        state["agent_trace"].append(f"synthesis_agent: {elapsed}s — brief generated")

    except Exception as e:
        elapsed = round(time.time() - start, 2)
        state["errors"].append(f"synthesis_agent failed: {str(e)}")
        state["agent_trace"].append(f"synthesis_agent: {elapsed}s — FAILED: {str(e)}")
        state["brief"] = None

    return state