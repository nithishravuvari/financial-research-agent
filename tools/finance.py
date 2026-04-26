# tools/finance.py
"""
Price history tool using yfinance.
Returns 90-day OHLCV data plus computed return metrics.
No API key required.
"""

import yfinance as yf
from datetime import datetime, timedelta
from typing import Optional


def get_price_history(ticker: str, days: int = 90) -> dict:
    """
    Fetch price history and compute return metrics for a ticker.

    Args:
        ticker: Stock ticker symbol, e.g. "NVDA"
        days: Number of calendar days of history to fetch (default 90)

    Returns:
        Dict with keys:
            ticker, current_price, currency,
            return_30d (%), return_90d (%),
            high_52w, low_52w,
            avg_volume,
            price_series (list of {date, close, volume}),
            company_name, sector, industry,
            market_cap,
            error
    """
    result = {
        "ticker": ticker.upper(),
        "current_price": None,
        "currency": "USD",
        "return_30d": None,
        "return_90d": None,
        "high_52w": None,
        "low_52w": None,
        "avg_volume": None,
        "price_series": [],
        "company_name": "",
        "sector": "",
        "industry": "",
        "market_cap": None,
        "error": None,
    }

    try:
        stock = yf.Ticker(ticker)

        # Fetch historical price data
        end_date = datetime.today()
        start_date = end_date - timedelta(days=max(days, 365))  # get 1yr for 52-week stats
        hist = stock.history(start=start_date.strftime("%Y-%m-%d"),
                             end=end_date.strftime("%Y-%m-%d"))

        if hist.empty:
            result["error"] = f"No price data found for ticker {ticker}"
            return result

        # Current price (most recent close)
        result["current_price"] = round(float(hist["Close"].iloc[-1]), 2)

        # 52-week high/low
        result["high_52w"] = round(float(hist["Close"].max()), 2)
        result["low_52w"] = round(float(hist["Close"].min()), 2)

        # Average volume (last 90 days)
        hist_90 = hist.tail(days)
        result["avg_volume"] = int(hist_90["Volume"].mean())

        # Return calculations
        current = hist["Close"].iloc[-1]

        if len(hist) >= 30:
            price_30d_ago = hist["Close"].iloc[-30]
            result["return_30d"] = round(
                ((current - price_30d_ago) / price_30d_ago) * 100, 2
            )

        if len(hist) >= 90:
            price_90d_ago = hist["Close"].iloc[-90]
            result["return_90d"] = round(
                ((current - price_90d_ago) / price_90d_ago) * 100, 2
            )

        # Price series for the requested period (compact format)
        result["price_series"] = [
            {
                "date": str(idx.date()),
                "close": round(float(row["Close"]), 2),
                "volume": int(row["Volume"]),
            }
            for idx, row in hist_90.iterrows()
        ]

        # Company metadata from yfinance info
        info = stock.info
        result["company_name"] = info.get("longName", ticker)
        result["sector"] = info.get("sector", "")
        result["industry"] = info.get("industry", "")
        result["currency"] = info.get("currency", "USD")

        market_cap = info.get("marketCap")
        if market_cap:
            result["market_cap"] = _format_market_cap(market_cap)

    except Exception as e:
        result["error"] = str(e)

    return result


def _format_market_cap(value: int) -> str:
    """Format market cap into a human-readable string."""
    if value >= 1_000_000_000_000:
        return f"${value / 1_000_000_000_000:.2f}T"
    elif value >= 1_000_000_000:
        return f"${value / 1_000_000_000:.2f}B"
    elif value >= 1_000_000:
        return f"${value / 1_000_000:.2f}M"
    return f"${value:,}"


if __name__ == "__main__":
    data = get_price_history("MSFT", days=90)
    print(f"Company:      {data['company_name']}")
    print(f"Sector:       {data['sector']}")
    print(f"Current:      ${data['current_price']}")
    print(f"Market cap:   {data['market_cap']}")
    print(f"30d return:   {data['return_30d']}%")
    print(f"90d return:   {data['return_90d']}%")
    print(f"52w high/low: ${data['high_52w']} / ${data['low_52w']}")
    print(f"Avg volume:   {data['avg_volume']:,}")
    print(f"Error:        {data['error']}")
