# tools/edgar.py
"""
SEC EDGAR tool.
Uses the free EDGAR full-text search API to find and parse 10-K filings.
No API key required — SEC provides this publicly.

Extracts:
  - Filing date
  - Risk Factors section (Item 1A)
  - Business description (Item 1)
"""

import re
import requests
import fitz  # PyMuPDF
from typing import Optional

EDGAR_COMPANY_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
EDGAR_SEARCH_URL = "https://efts.sec.gov/LATEST/search-index?q=%22{ticker}%22&dateRange=custom&startdt=2023-01-01&forms=10-K"
EDGAR_FILING_URL = "https://www.sec.gov/cgi-bin/browse-edgar"
EDGAR_ARCHIVES_URL = "https://www.sec.gov/Archives/edgar/data"

HEADERS = {
    "User-Agent": "FinancialResearchAgent research@example.com",  # SEC requires a User-Agent
    "Accept-Encoding": "gzip, deflate",
}


def fetch_10k(ticker: str) -> dict:
    """
    Fetch the most recent 10-K filing for a ticker from SEC EDGAR.

    Returns a dict with:
        ticker, cik, filed_date, business_description, risk_factors,
        filing_url, error (if any)
    """
    result = {
        "ticker": ticker.upper(),
        "cik": None,
        "filed_date": None,
        "business_description": "",
        "risk_factors": "",
        "filing_url": "",
        "error": None,
    }

    try:
        # Step 1: Resolve ticker → CIK
        cik = _get_cik(ticker)
        if not cik:
            result["error"] = f"Could not resolve CIK for ticker {ticker}"
            return result
        result["cik"] = cik

        # Step 2: Find latest 10-K filing
        filing_info = _get_latest_10k_filing(cik)
        if not filing_info:
            result["error"] = f"No 10-K filing found for {ticker} (CIK {cik})"
            return result

        result["filed_date"] = filing_info["filed_date"]
        result["filing_url"] = filing_info["filing_index_url"]

        # Step 3: Download and parse the filing document
        text = _download_filing_text(filing_info["document_url"])
        if not text:
            result["error"] = "Could not download filing document"
            return result

        # Step 4: Extract key sections
        result["business_description"] = _extract_section(text, section="item1")
        result["risk_factors"] = _extract_section(text, section="item1a")

    except Exception as e:
        result["error"] = str(e)

    return result


def _get_cik(ticker: str) -> Optional[str]:
    """Resolve a ticker symbol to its SEC CIK number."""
    try:
        resp = requests.get(
            "https://www.sec.gov/files/company_tickers.json",
            headers=HEADERS,
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()

        ticker_upper = ticker.upper()
        for entry in data.values():
            if entry.get("ticker", "").upper() == ticker_upper:
                # CIK must be zero-padded to 10 digits
                return str(entry["cik_str"]).zfill(10)
        return None

    except Exception as e:
        print(f"[edgar] CIK lookup failed: {e}")
        return None


def _get_latest_10k_filing(cik: str) -> Optional[dict]:
    """Get the most recent 10-K filing metadata from EDGAR."""
    try:
        url = EDGAR_COMPANY_URL.format(cik=cik)
        resp = requests.get(url, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        data = resp.json()

        filings = data.get("filings", {}).get("recent", {})
        forms = filings.get("form", [])
        dates = filings.get("filingDate", [])
        accession_numbers = filings.get("accessionNumber", [])
        primary_docs = filings.get("primaryDocument", [])

        # Find the most recent 10-K
        for i, form in enumerate(forms):
            if form == "10-K":
                accession = accession_numbers[i].replace("-", "")
                doc_name = primary_docs[i]
                filing_index_url = (
                    f"https://www.sec.gov/Archives/edgar/data/"
                    f"{int(cik)}/{accession}/{doc_name}"
                )
                return {
                    "filed_date": dates[i],
                    "accession_number": accession_numbers[i],
                    "document_url": filing_index_url,
                    "filing_index_url": (
                        f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany"
                        f"&CIK={cik}&type=10-K&dateb=&owner=include&count=1"
                    ),
                }
        return None

    except Exception as e:
        print(f"[edgar] Filing lookup failed for CIK {cik}: {e}")
        return None


def _download_filing_text(url: str) -> Optional[str]:
    """Download a filing document and extract plain text."""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=30)
        resp.raise_for_status()

        content_type = resp.headers.get("Content-Type", "")

        if "pdf" in content_type or url.endswith(".pdf"):
            # Parse PDF with PyMuPDF
            doc = fitz.open(stream=resp.content, filetype="pdf")
            text = ""
            for page in doc:
                text += page.get_text()
            doc.close()
            return text

        else:
            # HTML/text filing — strip tags
            soup_text = re.sub(r"<[^>]+>", " ", resp.text)
            soup_text = re.sub(r"\s+", " ", soup_text)
            return soup_text

    except Exception as e:
        print(f"[edgar] Download failed from {url}: {e}")
        return None


def _extract_section(text: str, section: str) -> str:
    """
    Extract a specific section from 10-K text.
    Targets Item 1 (Business) and Item 1A (Risk Factors).
    Returns up to 3000 characters to keep token cost reasonable.
    """
    patterns = {
        "item1": [
            r"item\s*1[\.\s]*business",
            r"part\s*i[\.\s]*item\s*1",
        ],
        "item1a": [
            r"item\s*1a[\.\s]*risk\s*factors",
            r"risk\s*factors",
        ],
    }

    next_section_patterns = [
        r"item\s*1b",
        r"item\s*2",
        r"unresolved\s*staff\s*comments",
        r"properties",
    ]

    text_lower = text.lower()
    start_idx = None

    for pattern in patterns.get(section, []):
        match = re.search(pattern, text_lower)
        if match:
            start_idx = match.end()
            break

    if start_idx is None:
        return ""

    # Find where the next section begins to delimit our extract
    end_idx = len(text)
    for pattern in next_section_patterns:
        match = re.search(pattern, text_lower[start_idx:])
        if match:
            candidate = start_idx + match.start()
            if candidate < end_idx:
                end_idx = candidate

    extracted = text[start_idx:end_idx].strip()

    # Clean up whitespace
    extracted = re.sub(r"\s+", " ", extracted)

    # Cap at 3000 chars to manage token usage
    return extracted[:3000]


if __name__ == "__main__":
    result = fetch_10k("AAPL")
    print(f"Ticker:      {result['ticker']}")
    print(f"CIK:         {result['cik']}")
    print(f"Filed:       {result['filed_date']}")
    print(f"Error:       {result['error']}")
    print(f"\nRisk Factors (first 500 chars):\n{result['risk_factors'][:500]}")
