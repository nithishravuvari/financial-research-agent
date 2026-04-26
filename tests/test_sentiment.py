# tests/test_sentiment.py
"""
Unit tests for tools/sentiment.py.
FinBERT pipeline is mocked — no model download needed during tests.
"""

import pytest
from unittest.mock import patch, MagicMock
from tools.sentiment import score_sentiment, score_sentiment_batch, _truncate_text, _label_to_signal


def _make_mock_pipeline(label: str = "positive", score: float = 0.92):
    """Return a mock pipeline callable that returns FinBERT-style output."""
    all_scores = {
        "positive": 0.0,
        "negative": 0.0,
        "neutral": 0.0,
    }
    all_scores[label] = score
    remaining = (1.0 - score) / 2
    for k in all_scores:
        if k != label:
            all_scores[k] = round(remaining, 4)

    mock = MagicMock()
    mock.return_value = [[{"label": k, "score": v} for k, v in all_scores.items()]]
    return mock


class TestScoreSentiment:
    @patch("tools.sentiment._get_pipeline")
    def test_returns_correct_structure(self, mock_get_pipe):
        mock_get_pipe.return_value = _make_mock_pipeline("positive", 0.92)
        result = score_sentiment("Nvidia reports record revenue.")

        required_keys = {"label", "confidence", "scores", "signal", "error"}
        assert required_keys.issubset(result.keys())

    @patch("tools.sentiment._get_pipeline")
    def test_positive_text_returns_bullish(self, mock_get_pipe):
        mock_get_pipe.return_value = _make_mock_pipeline("positive", 0.92)
        result = score_sentiment("Company beats earnings by 20%.")

        assert result["label"] == "positive"
        assert result["signal"] == "Bullish"
        assert result["error"] is None

    @patch("tools.sentiment._get_pipeline")
    def test_negative_text_returns_bearish(self, mock_get_pipe):
        mock_get_pipe.return_value = _make_mock_pipeline("negative", 0.88)
        result = score_sentiment("Company faces bankruptcy risk.")

        assert result["label"] == "negative"
        assert result["signal"] == "Bearish"

    @patch("tools.sentiment._get_pipeline")
    def test_neutral_text_returns_neutral(self, mock_get_pipe):
        mock_get_pipe.return_value = _make_mock_pipeline("neutral", 0.75)
        result = score_sentiment("The company held its annual general meeting.")

        assert result["label"] == "neutral"
        assert result["signal"] == "Neutral"

    def test_empty_text_returns_error(self):
        result = score_sentiment("")
        assert result["error"] is not None

    def test_whitespace_only_returns_error(self):
        result = score_sentiment("   ")
        assert result["error"] is not None

    @patch("tools.sentiment._get_pipeline")
    def test_confidence_is_between_0_and_1(self, mock_get_pipe):
        mock_get_pipe.return_value = _make_mock_pipeline("positive", 0.85)
        result = score_sentiment("Strong quarterly results.")

        assert 0.0 <= result["confidence"] <= 1.0

    @patch("tools.sentiment._get_pipeline")
    def test_scores_dict_has_all_three_labels(self, mock_get_pipe):
        mock_get_pipe.return_value = _make_mock_pipeline("positive", 0.85)
        result = score_sentiment("Revenue growth accelerates.")

        assert "positive" in result["scores"]
        assert "negative" in result["scores"]
        assert "neutral" in result["scores"]

    @patch("tools.sentiment._get_pipeline")
    def test_handles_pipeline_exception(self, mock_get_pipe):
        mock_get_pipe.side_effect = RuntimeError("Model load failed")
        result = score_sentiment("Some financial text.")
        assert result["error"] is not None


class TestScoreSentimentBatch:
    @patch("tools.sentiment._get_pipeline")
    def test_returns_list_with_aggregate(self, mock_get_pipe):
        mock_get_pipe.return_value = _make_mock_pipeline("positive", 0.85)
        texts = ["Good earnings.", "Strong growth.", "Beat expectations."]
        results = score_sentiment_batch(texts)

        # n results + 1 aggregate dict
        assert len(results) == len(texts) + 1
        assert "aggregate" in results[-1]

    @patch("tools.sentiment._get_pipeline")
    def test_aggregate_has_sample_size(self, mock_get_pipe):
        mock_get_pipe.return_value = _make_mock_pipeline("positive", 0.9)
        texts = ["A.", "B.", "C."]
        results = score_sentiment_batch(texts)

        aggregate = results[-1]["aggregate"]
        assert aggregate["sample_size"] == 3


class TestHelpers:
    def test_truncate_within_limit(self):
        text = "word " * 100
        result = _truncate_text(text, max_words=50)
        assert len(result.split()) == 50

    def test_truncate_no_op_when_under_limit(self):
        text = "short text"
        result = _truncate_text(text, max_words=500)
        assert result == text

    def test_label_to_signal_mapping(self):
        assert _label_to_signal("positive") == "Bullish"
        assert _label_to_signal("negative") == "Bearish"
        assert _label_to_signal("neutral") == "Neutral"
        assert _label_to_signal("unknown") == "Neutral"
