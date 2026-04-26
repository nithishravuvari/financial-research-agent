# agents/sentiment_agent.py
"""
Sentiment agent node for the LangGraph pipeline.

Runs FinBERT over:
  1. News headlines (from news_agent output)
  2. SEC risk factors excerpt (from sec_agent output, if available)

Produces an aggregated sentiment signal with per-source breakdown.
FinBERT runs locally — no API cost, deterministic, domain-specific.
"""

import time
from agents.state import ResearchState
from tools.sentiment import score_sentiment, score_sentiment_batch


def sentiment_agent(state: ResearchState) -> ResearchState:
    """
    LangGraph node: scores sentiment across news and SEC data.

    Reads:  state["news"], state["sec_data"]
    Writes: state["sentiment"], state["errors"], state["agent_trace"]

    Runs even if one source is missing — partial data is fine.
    """
    start = time.time()
    sentiment_result = {
        "news_sentiment": None,
        "sec_sentiment": None,
        "overall_signal": "Neutral",
        "overall_confidence": 0.0,
        "sources_scored": 0,
    }

    try:
        scored_sources = 0

        # --- Score news headlines ---
        news = state.get("news") or []
        if news:
            headlines = [
                a["title"] + ". " + (a.get("description") or "")
                for a in news
                if a.get("title")
            ]
            if headlines:
                batch_results = score_sentiment_batch(headlines)
                # Last item is the aggregate dict
                aggregate = batch_results[-1].get("aggregate", {})
                sentiment_result["news_sentiment"] = {
                    "signal": aggregate.get("signal", "Neutral"),
                    "confidence": aggregate.get("confidence", 0.0),
                    "scores": aggregate.get("scores", {}),
                    "sample_size": aggregate.get("sample_size", 0),
                }
                scored_sources += 1

        # --- Score SEC risk factors ---
        sec_data = state.get("sec_data") or {}
        risk_factors = sec_data.get("risk_factors", "")
        if risk_factors and len(risk_factors) > 100:
            sec_result = score_sentiment(risk_factors)
            if not sec_result.get("error"):
                sentiment_result["sec_sentiment"] = {
                    "signal": sec_result["signal"],
                    "confidence": sec_result["confidence"],
                    "scores": sec_result["scores"],
                }
                scored_sources += 1

        sentiment_result["sources_scored"] = scored_sources

        # --- Compute overall signal ---
        # Weight: news 60%, SEC 40% (news is more current)
        if scored_sources == 0:
            sentiment_result["overall_signal"] = "Neutral"
            sentiment_result["overall_confidence"] = 0.0

        elif scored_sources == 1:
            # Only one source available — use it directly
            source = sentiment_result["news_sentiment"] or sentiment_result["sec_sentiment"]
            sentiment_result["overall_signal"] = source["signal"]
            sentiment_result["overall_confidence"] = source["confidence"]

        else:
            # Both sources — weighted average of positive scores
            news_pos = sentiment_result["news_sentiment"]["scores"].get("positive", 0)
            news_neg = sentiment_result["news_sentiment"]["scores"].get("negative", 0)
            sec_pos  = sentiment_result["sec_sentiment"]["scores"].get("positive", 0)
            sec_neg  = sentiment_result["sec_sentiment"]["scores"].get("negative", 0)

            weighted_pos = (news_pos * 0.6) + (sec_pos * 0.4)
            weighted_neg = (news_neg * 0.6) + (sec_neg * 0.4)
            weighted_neu = 1.0 - weighted_pos - weighted_neg

            scores = {"positive": weighted_pos, "negative": weighted_neg, "neutral": weighted_neu}
            dominant = max(scores, key=scores.get)

            signal_map = {"positive": "Bullish", "negative": "Bearish", "neutral": "Neutral"}
            sentiment_result["overall_signal"] = signal_map[dominant]
            sentiment_result["overall_confidence"] = round(scores[dominant], 4)

        elapsed = round(time.time() - start, 2)
        state["sentiment"] = sentiment_result
        state["agent_trace"].append(
            f"sentiment_agent: {elapsed}s — {sentiment_result['overall_signal']} "
            f"({sentiment_result['sources_scored']} sources)"
        )

    except Exception as e:
        elapsed = round(time.time() - start, 2)
        state["sentiment"] = sentiment_result   # partial result is better than nothing
        state["errors"].append(f"sentiment_agent failed: {str(e)}")
        state["agent_trace"].append(f"sentiment_agent: {elapsed}s — FAILED: {str(e)}")

    return state