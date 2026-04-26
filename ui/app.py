# ui/app.py
import json
import time
import sys
import os
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv(
    dotenv_path=os.path.join(os.path.dirname(__file__), "..", ".env"),
    override=True,
    encoding="utf-8-sig",
)

st.set_page_config(
    page_title="Financial Research Agent",
    page_icon="📊",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;700&family=IBM+Plex+Mono:wght@300;400;500&family=IBM+Plex+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 3rem 2rem 5rem; max-width: 860px; }

/* Header */
.logo-tag {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.62rem;
    letter-spacing: 0.2em;
    color: #e8a838;
    text-transform: uppercase;
    margin-bottom: 0.4rem;
}
.logo-title {
    font-family: 'Playfair Display', serif;
    font-size: 2.4rem;
    font-weight: 700;
    color: #e8edf2;
    line-height: 1;
    letter-spacing: -0.02em;
    margin-bottom: 0.4rem;
}
.logo-sub {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.68rem;
    color: #4a6080;
    letter-spacing: 0.1em;
    margin-bottom: 2rem;
}

/* Input */
.stTextInput input {
    background: #0d1117 !important;
    border: 1px solid #1a2332 !important;
    border-radius: 3px !important;
    color: #e8edf2 !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 1rem !important;
    letter-spacing: 0.08em !important;
    padding: 0.75rem 1rem !important;
}
.stTextInput input:focus {
    border-color: #e8a838 !important;
    box-shadow: none !important;
}
.stTextInput input::placeholder { color: #2d4055 !important; }

/* Button */
.stButton > button {
    background: #e8a838 !important;
    color: #080c10 !important;
    border: none !important;
    border-radius: 3px !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.78rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.15em !important;
    text-transform: uppercase !important;
    padding: 0.75rem 1.5rem !important;
    width: 100% !important;
}
.stButton > button:hover { background: #f0b84a !important; }

/* Quick picks */
.picks { display: flex; gap: 0.5rem; flex-wrap: wrap; margin-top: 0.75rem; margin-bottom: 1.5rem; }
.pick {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.68rem;
    color: #8a9bb0;
    border: 1px solid #2d4055;
    padding: 0.2rem 0.6rem;
    border-radius: 2px;
    letter-spacing: 0.08em;
}

/* Pipeline */
.pipe-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.6rem;
    letter-spacing: 0.2em;
    color: #8a9bb0;
    text-transform: uppercase;
    margin-bottom: 0.5rem;
}
.agent-row {
    display: flex;
    align-items: center;
    gap: 1rem;
    padding: 0.5rem 0.75rem;
    border-left: 2px solid #1a2332;
    margin-bottom: 0.2rem;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.76rem;
    color: #2d4055;
}
.agent-row.done    { border-left-color: #22c55e; color: #e8edf2; }
.agent-row.running { border-left-color: #e8a838; color: #e8a838; }
.agent-row.failed  { border-left-color: #ef4444; color: #ef4444; }
.agent-name { min-width: 110px; }
.agent-msg  { flex: 1; opacity: 0.75; }
.agent-time { color: #e8a838; font-size: 0.68rem; }

/* Brief */
.brief-top {
    margin: 2.5rem 0 0;
    padding-bottom: 1rem;
    border-bottom: 1px solid #1a2332;
}
.brief-ticker {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.15em;
    color: #e8a838;
    text-transform: uppercase;
    margin-bottom: 0.3rem;
}
.brief-company {
    font-family: 'Playfair Display', serif;
    font-size: 1.8rem;
    color: #e8edf2;
    font-weight: 400;
    line-height: 1.1;
}
.brief-gen {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.6rem;
    color: #2d4055;
    letter-spacing: 0.08em;
    margin-top: 0.4rem;
}

/* Price row */
.price-strip {
    display: flex;
    gap: 0;
    margin: 1.5rem 0;
    border: 1px solid #1a2332;
    border-radius: 3px;
    overflow: hidden;
}
.price-cell {
    flex: 1;
    padding: 0.75rem 1rem;
    border-right: 1px solid #1a2332;
    background: #0d1117;
}
.price-cell:last-child { border-right: none; }
.price-val {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.1rem;
    font-weight: 500;
    color: #e8edf2;
    margin-bottom: 0.15rem;
}
.price-val.pos { color: #22c55e; }
.price-val.neg { color: #ef4444; }
.price-lbl {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.58rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #2d4055;
}

/* Section */
.sec-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.6rem;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: #8a9bb0;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid #2d4055;
    margin-bottom: 0.75rem;
    margin-top: 1.5rem;
}

/* Summary text */
.body-text {
    font-family: 'IBM Plex Sans', sans-serif;
    font-size: 0.95rem;
    color: #8a9bb0;
    line-height: 1.85;
    font-weight: 300;
}

/* Signal */
.signal {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    padding: 0.25rem 0.75rem;
    border-radius: 2px;
    margin-bottom: 0.75rem;
}
.signal-bullish { background:#0d2818; color:#22c55e; border:1px solid #1a4a2a; }
.signal-bearish { background:#2a0d0d; color:#ef4444; border:1px solid #4a1a1a; }
.signal-neutral { background:#141a24; color:#8a9bb0; border:1px solid #2a3040; }

/* Risks */
.risk-row {
    display: flex;
    gap: 0.75rem;
    align-items: flex-start;
    padding: 0.6rem 0;
    border-bottom: 1px solid #0d1117;
    font-family: 'IBM Plex Sans', sans-serif;
    font-size: 0.9rem;
    color: #8a9bb0;
    font-weight: 300;
    line-height: 1.5;
}
.risk-n {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.6rem;
    color: #e8a838;
    min-width: 20px;
    margin-top: 3px;
    flex-shrink: 0;
}

/* Citations */
.cite-row {
    display: flex;
    gap: 0.75rem;
    padding: 0.55rem 0;
    border-bottom: 1px solid #0d1117;
    align-items: flex-start;
}
.cite-n {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.6rem;
    color: #2d4055;
    min-width: 20px;
    margin-top: 2px;
    flex-shrink: 0;
}
.cite-info { flex: 1; }
.cite-title {
    font-family: 'IBM Plex Sans', sans-serif;
    font-size: 0.85rem;
    font-weight: 300;
    color: #4a8ab0;
    text-decoration: none;
    line-height: 1.4;
}
.cite-src {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.6rem;
    color: #2d4055;
    margin-top: 2px;
}

/* Gaps */
.gap-item {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    color: #7a5820;
    padding: 0.35rem 0;
    border-bottom: 1px solid #1a1810;
}

/* Trace expander — covers all Streamlit versions */
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p,
[data-testid="stExpanderToggleIcon"],
.streamlit-expanderHeader,
.streamlit-expanderHeader p {
    font-family: "IBM Plex Mono", monospace !important;
    font-size: 0.7rem !important;
    letter-spacing: 0.1em !important;
    color: #8a9bb0 !important;
}
/* Trace expander */
details summary {
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.65rem !important;
    letter-spacing: 0.12em !important;
    color: #8a9bb0 !important;
}
.streamlit-expanderHeader p {
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.65rem !important;
    letter-spacing: 0.12em !important;
    color: #8a9bb0 !important;
}
.trace-wrap {
    background: #0d1117;
    border: 1px solid #1a2332;
    border-radius: 3px;
    padding: 0.75rem 1rem;
    margin-top: 0.5rem;
}
.trace-line {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.7rem;
    padding: 0.18rem 0;
    color: #4a9070;
    letter-spacing: 0.02em;
}
.trace-err { color: #c04040; }

</style>
""", unsafe_allow_html=True)

API_URL = os.getenv("API_URL", "http://localhost:8000")

AGENT_LABELS = {
    "news_agent":      ("NEWS",  "Fetching recent articles"),
    "sec_agent":       ("SEC",   "Downloading 10-K filing"),
    "price_agent":     ("PRICE", "Fetching market data"),
    "sentiment_agent": ("SENT",  "Scoring with FinBERT"),
    "synthesis_agent": ("SYNTH", "Generating brief"),
}

TICKERS = ["AAPL", "NVDA", "MSFT", "TSLA", "GOOGL", "AMZN", "META", "JPM"]


def run_pipeline_direct(ticker):
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from agents.state import initial_state
    from agents.news_agent import news_agent
    from agents.sec_agent import sec_agent
    from agents.price_agent import price_agent
    from agents.sentiment_agent import sentiment_agent
    from agents.synthesis_agent import synthesis_agent

    state = initial_state(ticker)
    pipeline = [
        ("news_agent",      news_agent,      "NEWS",  "Fetching recent articles"),
        ("sec_agent",       sec_agent,       "SEC",   "Downloading 10-K filing"),
        ("price_agent",     price_agent,     "PRICE", "Fetching market data"),
        ("sentiment_agent", sentiment_agent, "SENT",  "Scoring with FinBERT"),
        ("synthesis_agent", synthesis_agent, "SYNTH", "Generating brief"),
    ]
    for agent_name, fn, label, msg in pipeline:
        yield {"type": "progress", "agent": agent_name, "status": "running",
               "message": msg, "label": label}
        state = fn(state)
        trace   = next((t for t in reversed(state["agent_trace"]) if agent_name in t), msg)
        errors  = [e for e in state["errors"] if agent_name in e]
        elapsed = None
        try:
            elapsed = float(trace.split(":")[1].split("s")[0].strip())
        except Exception:
            pass
        yield {"type": "progress", "agent": agent_name,
               "status": "failed" if errors else "done",
               "message": trace, "label": label, "elapsed": elapsed}

    if state["brief"]:
        brief = json.loads(state["brief"])
        brief["errors"] = state.get("errors", [])
        yield {"type": "complete", "brief": brief}
    else:
        yield {"type": "error", "message": str(state["errors"])}


def stream_from_api(ticker):
    try:
        with requests.post(f"{API_URL}/research/stream",
                           json={"ticker": ticker}, stream=True, timeout=120) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if line and line.startswith(b"data: "):
                    event = json.loads(line[6:])
                    # Enrich with label from our map
                    agent = event.get("agent", "")
                    if agent in AGENT_LABELS:
                        event["label"] = AGENT_LABELS[agent][0]
                    yield event
    except requests.exceptions.ConnectionError:
        yield from run_pipeline_direct(ticker)


def signal_cls(s):
    return {"Bullish": "signal-bullish", "Bearish": "signal-bearish"}.get(s, "signal-neutral")

def signal_icon(s):
    return {"Bullish": "▲", "Bearish": "▼"}.get(s, "◆")

def fmt_val(v, pct=False):
    if v is None:
        return "—", ""
    s = f"+{v:.2f}%" if v >= 0 else f"{v:.2f}%"
    css = "pos" if v >= 0 else "neg"
    return s, css


def render_brief(brief):
    ticker  = brief.get("ticker", "")
    company = brief.get("company_name", "")
    gen_at  = brief.get("generated_at", "")[:19].replace("T", " ")

    # ── Header ──
    st.markdown(f"""
    <div class="brief-top">
        <div class="brief-ticker">{ticker} · INVESTMENT BRIEF</div>
        <div class="brief-company">{company}</div>
        <div class="brief-gen">GENERATED {gen_at} UTC</div>
    </div>
    """, unsafe_allow_html=True)

    # ── Price strip ──
    trace  = brief.get("agent_trace", [])
    p_line = next((t for t in trace if "price_agent" in t), "")
    price_val = r30 = r30_css = r90 = r90_css = None
    if "|" in p_line:
        try:
            parts     = p_line.split("|")
            price_val = parts[0].split("—")[-1].strip()
            r30_raw   = float(parts[1].split(":")[-1].strip().replace("%",""))
            r90_raw   = float(parts[2].split(":")[-1].strip().replace("%",""))
            r30, r30_css = fmt_val(r30_raw)
            r90, r90_css = fmt_val(r90_raw)
        except Exception:
            pass

    st.markdown(f"""
    <div class="price-strip">
        <div class="price-cell">
            <div class="price-val">{price_val or "—"}</div>
            <div class="price-lbl">Current Price</div>
        </div>
        <div class="price-cell">
            <div class="price-val {r30_css or ''}">{r30 or "—"}</div>
            <div class="price-lbl">30-Day Return</div>
        </div>
        <div class="price-cell">
            <div class="price-val {r90_css or ''}">{r90 or "—"}</div>
            <div class="price-lbl">90-Day Return</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Summary ──
    st.markdown('<div class="sec-label">Executive Summary</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="body-text">{brief.get("summary","")}</div>', unsafe_allow_html=True)

    # ── Price context ──
    if brief.get("price_context"):
        st.markdown('<div class="sec-label">Price Context</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="body-text">{brief["price_context"]}</div>', unsafe_allow_html=True)

    # ── Sentiment ──
    sent   = brief.get("sentiment", {}) or {}
    sig    = sent.get("overall_signal", "Neutral")
    badge  = signal_cls(sig)
    icon   = signal_icon(sig)
    st.markdown('<div class="sec-label">Sentiment Signal</div>', unsafe_allow_html=True)
    st.markdown(f'<span class="signal {badge}">{icon}&nbsp; {sig}</span>', unsafe_allow_html=True)
    st.markdown(f'<div class="body-text">{brief.get("sentiment_analysis","")}</div>', unsafe_allow_html=True)

    # ── Key risks ──
    risks = brief.get("key_risks", [])
    if risks:
        st.markdown('<div class="sec-label">Key Risks</div>', unsafe_allow_html=True)
        rows = "".join(
            f'<div class="risk-row"><span class="risk-n">{str(i+1).zfill(2)}</span>{r}</div>'
            for i, r in enumerate(risks)
        )
        st.markdown(rows, unsafe_allow_html=True)

    # ── Sources ──
    citations = brief.get("citations", [])
    if citations:
        st.markdown('<div class="sec-label">Sources</div>', unsafe_allow_html=True)
        rows = ""
        for i, c in enumerate(citations[:8]):
            url    = c.get("url","")
            title  = c.get("title","")[:70] + ("…" if len(c.get("title","")) > 70 else "")
            source = c.get("source","")
            link   = f'<a class="cite-title" href="{url}" target="_blank">{title}</a>' if url \
                     else f'<span class="cite-title">{title}</span>'
            rows  += f'''<div class="cite-row">
                <span class="cite-n">{str(i+1).zfill(2)}</span>
                <div class="cite-info">{link}<div class="cite-src">{source}</div></div>
            </div>'''
        st.markdown(rows, unsafe_allow_html=True)

    # ── Data gaps ──
    gaps = brief.get("data_gaps", [])
    if gaps:
        st.markdown('<div class="sec-label">Data Gaps</div>', unsafe_allow_html=True)
        rows = "".join(f'<div class="gap-item">⚠&nbsp; {g}</div>' for g in gaps)
        st.markdown(rows, unsafe_allow_html=True)

    # ── Trace ──
    with st.expander("▸  PIPELINE TRACE", expanded=False):
        ok_rows  = "".join(f'<div class="trace-line">✓  {t}</div>' for t in trace)
        err_rows = "".join(f'<div class="trace-line trace-err">✗  {e}</div>'
                           for e in brief.get("errors", []))
        st.markdown(f'<div class="trace-wrap">{ok_rows}{err_rows}</div>', unsafe_allow_html=True)


def main():
    # ── Header ──
    st.markdown("""
    <div class="logo-tag">Multi-Agent · LangGraph · FinBERT · GPT-4o-mini</div>
    <div class="logo-title">Financial Research Agent</div>
    <div class="logo-sub">NEWS &nbsp;·&nbsp; SEC EDGAR &nbsp;·&nbsp; PRICE DATA &nbsp;·&nbsp; SENTIMENT &nbsp;·&nbsp; AI SYNTHESIS</div>
    """, unsafe_allow_html=True)

    # ── Search ──
    col_in, col_btn = st.columns([5, 1])
    with col_in:
        ticker = st.text_input(
            "ticker",
            placeholder="ENTER TICKER  —  e.g. AAPL  /  NVDA  /  TSLA",
            label_visibility="collapsed",
        ).upper().strip()
    with col_btn:
        run = st.button("RUN →", use_container_width=True)

    chips = " ".join(f'<span class="pick">{t}</span>' for t in TICKERS)
    st.markdown(f'<div class="picks">{chips}</div>', unsafe_allow_html=True)

    st.divider()

    if run and ticker:
        if not ticker.isalpha():
            st.error(f"Invalid ticker '{ticker}' — letters only.")
            return

        st.markdown('<div class="pipe-label">▸ &nbsp; Pipeline Execution</div>', unsafe_allow_html=True)

        # Pre-render waiting slots
        slots = {}
        for agent_name, (label, msg) in AGENT_LABELS.items():
            slots[agent_name] = st.empty()
            slots[agent_name].markdown(
                f'<div class="agent-row waiting">'
                f'<span class="agent-name">{label}</span>'
                f'<span class="agent-msg">{msg}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

        brief_slot = st.empty()

        try:
            for event in stream_from_api(ticker):
                etype   = event.get("type")
                agent   = event.get("agent", "")
                status  = event.get("status", "running")
                message = event.get("message", "")
                label   = event.get("label", agent.upper()[:5])
                elapsed = event.get("elapsed")

                if etype == "progress" and agent in slots:
                    elapsed_html = f'<span class="agent-time">{elapsed}s</span>' if elapsed \
                                   else '<span class="agent-time">···</span>'
                    # Clean up the message — strip agent prefix
                    msg_clean = message
                    for prefix in ["news_agent:", "sec_agent:", "price_agent:",
                                   "sentiment_agent:", "synthesis_agent:"]:
                        msg_clean = msg_clean.replace(prefix, "").strip()

                    slots[agent].markdown(
                        f'<div class="agent-row {status}">'
                        f'<span class="agent-name">{label}</span>'
                        f'<span class="agent-msg">{msg_clean}</span>'
                        f'{elapsed_html}'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

                elif etype == "complete":
                    with brief_slot.container():
                        render_brief(event.get("brief", {}))

                elif etype == "error":
                    st.error(event.get("message", "Unknown error"))

        except Exception as e:
            st.error(f"Error: {e}")

    elif run and not ticker:
        st.warning("Please enter a ticker symbol.")


if __name__ == "__main__":
    main()