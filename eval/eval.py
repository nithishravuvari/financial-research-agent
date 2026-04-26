# eval/eval.py
"""
Evaluation script for the research pipeline.

Runs the full pipeline on a set of test tickers and measures:
  - Tool success rate per agent
  - Brief completeness (all required fields populated)
  - Sentiment coverage (how many sources were scored)
  - Latency per agent
  - Overall pipeline success rate

Run:
  python -m eval.eval
  python -m eval.eval --tickers AAPL MSFT NVDA
"""

import argparse
import json
import time
from dataclasses import dataclass, field
from typing import Optional

from agents.state import initial_state
from agents.news_agent import news_agent
from agents.sec_agent import sec_agent
from agents.price_agent import price_agent
from agents.sentiment_agent import sentiment_agent
from agents.synthesis_agent import synthesis_agent


# ── Config ────────────────────────────────────────────────────────────────────

DEFAULT_TICKERS = ["AAPL", "MSFT", "NVDA", "GOOGL", "TSLA"]


# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass
class TickerResult:
    ticker: str

    # Agent success flags
    news_ok: bool = False
    sec_ok: bool = False
    price_ok: bool = False
    sentiment_ok: bool = False
    synthesis_ok: bool = False

    # Latencies (seconds)
    news_latency: Optional[float] = None
    sec_latency: Optional[float] = None
    price_latency: Optional[float] = None
    sentiment_latency: Optional[float] = None
    synthesis_latency: Optional[float] = None
    total_latency: Optional[float] = None

    # Quality metrics
    articles_fetched: int = 0
    sec_filed_date: Optional[str] = None
    sentiment_sources: int = 0
    sentiment_signal: Optional[str] = None
    brief_fields_populated: int = 0
    brief_fields_total: int = 6        # summary, key_risks, sentiment_analysis,
                                       # price_context, company_name, ticker
    errors: list[str] = field(default_factory=list)

    @property
    def agents_succeeded(self) -> int:
        return sum([self.news_ok, self.sec_ok, self.price_ok,
                    self.sentiment_ok, self.synthesis_ok])

    @property
    def completeness_score(self) -> float:
        """Brief completeness 0–1."""
        return self.brief_fields_populated / self.brief_fields_total

    @property
    def overall_pass(self) -> bool:
        """Pass if synthesis succeeded and at least 3 agents got data."""
        return self.synthesis_ok and self.agents_succeeded >= 3


# ── Runner ────────────────────────────────────────────────────────────────────

def run_single(ticker: str) -> TickerResult:
    """Run the full pipeline for one ticker and return a TickerResult."""
    result = TickerResult(ticker=ticker)
    state = initial_state(ticker)
    total_start = time.time()

    # ── news agent ────────────────────────────────────────────────────────────
    t = time.time()
    state = news_agent(state)
    result.news_latency = round(time.time() - t, 2)
    news = state.get("news") or []
    result.news_ok = len(news) > 0
    result.articles_fetched = len(news)

    # ── sec agent ─────────────────────────────────────────────────────────────
    t = time.time()
    state = sec_agent(state)
    result.sec_latency = round(time.time() - t, 2)
    sec = state.get("sec_data") or {}
    result.sec_ok = bool(sec and not sec.get("error"))
    result.sec_filed_date = sec.get("filed_date") if result.sec_ok else None

    # ── price agent ───────────────────────────────────────────────────────────
    t = time.time()
    state = price_agent(state)
    result.price_latency = round(time.time() - t, 2)
    price = state.get("price_data") or {}
    result.price_ok = bool(price and not price.get("error") and price.get("current_price"))

    # ── sentiment agent ───────────────────────────────────────────────────────
    t = time.time()
    state = sentiment_agent(state)
    result.sentiment_latency = round(time.time() - t, 2)
    sent = state.get("sentiment") or {}
    result.sentiment_ok = bool(sent and sent.get("overall_signal"))
    result.sentiment_sources = sent.get("sources_scored", 0)
    result.sentiment_signal = sent.get("overall_signal")

    # ── synthesis agent ───────────────────────────────────────────────────────
    t = time.time()
    state = synthesis_agent(state)
    result.synthesis_latency = round(time.time() - t, 2)

    if state.get("brief"):
        brief = json.loads(state["brief"])
        result.synthesis_ok = True
        # Count non-empty required fields
        required = ["summary", "key_risks", "sentiment_analysis",
                    "price_context", "company_name", "ticker"]
        result.brief_fields_populated = sum(
            1 for f in required
            if brief.get(f) and brief[f] != [] and brief[f] != ""
        )

    result.total_latency = round(time.time() - total_start, 2)
    result.errors = state.get("errors", [])
    return result


# ── Reporter ──────────────────────────────────────────────────────────────────

def print_report(results: list[TickerResult]):
    WIDTH = 70
    print("\n" + "=" * WIDTH)
    print(" PIPELINE EVALUATION REPORT")
    print("=" * WIDTH)

    # Per-ticker table
    header = f"{'Ticker':<8} {'News':>5} {'SEC':>5} {'Price':>6} {'Sent':>5} {'Brief':>6} {'Time':>7} {'Pass':>5}"
    print(f"\n{header}")
    print("-" * WIDTH)

    for r in results:
        row = (
            f"{r.ticker:<8}"
            f" {'✓' if r.news_ok else '✗':>5}"
            f" {'✓' if r.sec_ok else '✗':>5}"
            f" {'✓' if r.price_ok else '✗':>6}"
            f" {'✓' if r.sentiment_ok else '✗':>5}"
            f" {r.completeness_score:.0%}  "
            f" {str(r.total_latency)+'s':>7}"
            f" {'PASS' if r.overall_pass else 'FAIL':>5}"
        )
        print(row)

    print("-" * WIDTH)

    # Aggregate stats
    n = len(results)
    pass_rate   = sum(1 for r in results if r.overall_pass) / n
    news_rate   = sum(1 for r in results if r.news_ok) / n
    sec_rate    = sum(1 for r in results if r.sec_ok) / n
    price_rate  = sum(1 for r in results if r.price_ok) / n
    sent_rate   = sum(1 for r in results if r.sentiment_ok) / n
    avg_latency = sum(r.total_latency for r in results if r.total_latency) / n
    avg_sources = sum(r.sentiment_sources for r in results) / n
    avg_complete = sum(r.completeness_score for r in results) / n

    print(f"\n{'SUMMARY':}")
    print(f"  Tickers evaluated  : {n}")
    print(f"  Overall pass rate  : {pass_rate:.0%}")
    print(f"  News success rate  : {news_rate:.0%}")
    print(f"  SEC success rate   : {sec_rate:.0%}")
    print(f"  Price success rate : {price_rate:.0%}")
    print(f"  Sentiment success  : {sent_rate:.0%}")
    print(f"  Avg brief complete : {avg_complete:.0%}")
    print(f"  Avg sentiment srcs : {avg_sources:.1f} / 2")
    print(f"  Avg total latency  : {avg_latency:.1f}s")

    # Errors
    all_errors = [(r.ticker, e) for r in results for e in r.errors]
    if all_errors:
        print(f"\n{'ERRORS':}")
        for ticker, err in all_errors:
            print(f"  [{ticker}] {err}")
    else:
        print(f"\n  No errors across all tickers.")

    print("=" * WIDTH + "\n")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Evaluate the research pipeline")
    parser.add_argument(
        "--tickers", nargs="+",
        default=DEFAULT_TICKERS,
        help="Ticker symbols to evaluate (default: AAPL MSFT NVDA GOOGL TSLA)"
    )
    args = parser.parse_args()

    tickers = [t.upper() for t in args.tickers]
    print(f"\nRunning evaluation on: {', '.join(tickers)}")
    print("This will take ~2-3 minutes (FinBERT loads once, then runs fast)...\n")

    results = []
    for ticker in tickers:
        print(f"  [{ticker}] running...", end=" ", flush=True)
        try:
            result = run_single(ticker)
            status = "PASS" if result.overall_pass else "FAIL"
            print(f"{status} ({result.total_latency}s)")
            results.append(result)
        except Exception as e:
            print(f"CRASH: {e}")
            r = TickerResult(ticker=ticker)
            r.errors = [str(e)]
            results.append(r)

    print_report(results)


if __name__ == "__main__":
    main()