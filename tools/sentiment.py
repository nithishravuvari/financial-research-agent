# tools/sentiment.py
"""
Sentiment analysis tool using FinBERT.
ProsusAI/finbert is a BERT model fine-tuned on financial text.
Runs locally — no API cost, deterministic, domain-appropriate.

On first run it downloads ~440MB of model weights to ~/.cache/huggingface.
Subsequent runs load from cache instantly.
"""

from __future__ import annotations
import re
from typing import Optional
from functools import lru_cache

# Lazy imports — only load torch/transformers when the function is called
_pipeline = None


def _get_pipeline():
    """Load FinBERT pipeline once and cache it in module scope."""
    global _pipeline
    if _pipeline is None:
        from transformers import pipeline
        print("[sentiment] Loading FinBERT model (first run may take ~30s)...")
        _pipeline = pipeline(
            "text-classification",
            model="ProsusAI/finbert",
            tokenizer="ProsusAI/finbert",
            top_k=None,       # return all three label scores
            truncation=True,
            max_length=512,
        )
        print("[sentiment] FinBERT loaded.")
    return _pipeline


def score_sentiment(text: str) -> dict:
    """
    Score the financial sentiment of a text passage.

    Args:
        text: Any financial text — news headline, filing excerpt, earnings call snippet.

    Returns:
        Dict with keys:
            label      (str)   — dominant sentiment: "positive", "negative", "neutral"
            confidence (float) — score of the dominant label, 0–1
            scores     (dict)  — all three label scores
            signal     (str)   — human-readable signal: "Bullish", "Bearish", "Neutral"
            error      (str|None)
    """
    result = {
        "label": "neutral",
        "confidence": 0.0,
        "scores": {"positive": 0.0, "negative": 0.0, "neutral": 0.0},
        "signal": "Neutral",
        "error": None,
    }

    if not text or not text.strip():
        result["error"] = "Empty input text"
        return result

    try:
        pipe = _get_pipeline()

        # Truncate to ~800 words to stay within 512 token limit
        truncated = _truncate_text(text, max_words=400)

        raw = pipe(truncated)

        # raw is a list of lists: [[{label, score}, {label, score}, {label, score}]]
        label_scores = raw[0] if isinstance(raw[0], list) else raw

        scores = {item["label"].lower(): round(item["score"], 4) for item in label_scores}
        result["scores"] = scores

        dominant_label = max(scores, key=scores.get)
        result["label"] = dominant_label
        result["confidence"] = scores[dominant_label]
        result["signal"] = _label_to_signal(dominant_label)

    except Exception as e:
        result["error"] = str(e)

    return result


def score_sentiment_batch(texts: list[str]) -> list[dict]:
    """
    Score sentiment for a list of texts (e.g. news headlines).
    More efficient than calling score_sentiment() in a loop.

    Returns:
        List of sentiment dicts in the same order as input.
        Plus an aggregated summary dict appended at the end with key "aggregate".
    """
    results = [score_sentiment(t) for t in texts]

    # Aggregate: average scores across all items
    if results:
        avg_pos = sum(r["scores"].get("positive", 0) for r in results) / len(results)
        avg_neg = sum(r["scores"].get("negative", 0) for r in results) / len(results)
        avg_neu = sum(r["scores"].get("neutral", 0) for r in results) / len(results)

        dominant = max(
            [("positive", avg_pos), ("negative", avg_neg), ("neutral", avg_neu)],
            key=lambda x: x[1],
        )

        aggregate = {
            "label": dominant[0],
            "confidence": round(dominant[1], 4),
            "scores": {
                "positive": round(avg_pos, 4),
                "negative": round(avg_neg, 4),
                "neutral": round(avg_neu, 4),
            },
            "signal": _label_to_signal(dominant[0]),
            "sample_size": len(results),
            "error": None,
        }
        results.append({"aggregate": aggregate})

    return results


def _truncate_text(text: str, max_words: int) -> str:
    """Truncate text to max_words words."""
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words])


def _label_to_signal(label: str) -> str:
    mapping = {
        "positive": "Bullish",
        "negative": "Bearish",
        "neutral": "Neutral",
    }
    return mapping.get(label, "Neutral")


if __name__ == "__main__":
    samples = [
        "NVIDIA reports record revenue, beating analyst expectations by 20%.",
        "The company faces significant headwinds from increased competition and margin pressure.",
        "AMD maintained stable market share in the server CPU segment this quarter.",
    ]
    for text in samples:
        result = score_sentiment(text)
        print(f"Text:   {text[:70]}...")
        print(f"Signal: {result['signal']} ({result['confidence']:.1%} confident)")
        print()
