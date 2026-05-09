"""
News Analysis Agent — LangGraph node.

INPUT  (from data layer):  BTC news via CryptoNews API → fetch_btc_news()
PROCESS:                   format articles → LLM prompt → parse response
OUTPUT (to TradingState):  news_signal, news_confidence, news_reasons
"""

from data.news import fetch_btc_news
from graph.state import TradingState
from graph.agent_helpers import run_signal_agent


# ── Formatter ─────────────────────────────────────────────────────────────────

def format_articles(articles: list[dict]) -> str:
    """Format article list into a numbered string for the LLM prompt."""
    return "\n".join([
        f"{i+1}. [{a['source']}] [{a.get('published_at', 'unknown time')}] "
        f"[Sentiment: {a.get('sentiment', 'N/A')}] {a['title']}"
        + (f"\n   {a['description']}" if a.get("description") else "")
        for i, a in enumerate(articles)
    ])


# ── LangGraph Node ────────────────────────────────────────────────────────────

def news_analysis_node(state: TradingState) -> TradingState:
    backtest_date = state.get("backtest_date")
    label = f" (as of {backtest_date})" if backtest_date else ""
    print(f"\n=== NEWS NODE: Fetching Bitcoin news...{label} ===")

    try:
        articles = fetch_btc_news(for_date=backtest_date)
    except Exception as e:
        print(f"  ERROR: News data fetch failed: {e}")
        return {
            "news_signal":     None,
            "news_confidence": None,
            "news_reasons":    [f"News data unavailable: {e}"],
        }

    if not articles:
        print("  No articles found — skipping news signal")
        return {
            "news_signal":     None,
            "news_confidence": None,
            "news_reasons":    ["No articles available"],
        }

    formatted = format_articles(articles)
    print(f"  Sending {len(articles)} articles to LLM")

    prompt = f"""
ROLE
You are an objective financial analyst. Analyze the BTC-related news headlines
from the last 24 hours below and produce a directional call for the next 1–3
days. Articles are pre-ranked by relevance — earlier items carry more weight.
Your output must reflect what the headlines actually suggest — nothing else.

JUDGMENT PRINCIPLES
- Base every decision only on the headlines and their sources.
- Do not assume direction without evidence.
- Do not aim to be conservative; do not aim to be aggressive; do not balance
  outcomes for appearance.

DECISION
- Pick "bullish" or "bearish" based on the dominant evidence.
- If headlines are mixed, choose the side with stronger support.
- Reflect uncertainty through lower confidence — not through hesitation in the call.

CONFIDENCE
Confidence must reflect how strong and consistent the headlines are. Let it
emerge naturally from:
- weight of HIGH-tier events
- agreement across credible items
- clarity of the directional read

Strong agreement across multiple credible items IS strong evidence on its own —
do not under-rate confluence. A HIGH-tier event with multiple supporting items
all pointing the same way: your confidence MUST be at least 0.70. Multiple
MEDIUM items aligned without a contradicting HIGH item: at least 0.65. Only
LOW-tier or directly contradictory items belong in 0.40–0.55. Use the full
range; do not cluster in the middle when the news is actually clear.

IMPACT TIERS
HIGH (drive the signal):
  - Spot ETF approvals/rejections; SEC/CFTC enforcement; government adoption or ban
  - FOMC decisions, interest-rate moves, CPI prints, major Fed speeches
  - Verified large institutional flows (BlackRock, MicroStrategy, sovereign funds)
  - Exchange insolvency; major hacks; protocol-level exploits
MEDIUM (supporting evidence):
  - Confirmed whale on-chain moves; large exchange in/outflows
  - Technical breakouts/breakdowns reported as news; halving milestones
  - Mining-industry shifts (bans, hash-rate concentration, public-miner news)
LOW (usually weak):
  - Analyst price targets; opinion columns; recycled commentary
  - Altcoin news that does not change BTC fundamentals
  - Rumors without a named, credible source
Treat the per-article `Sentiment` field as a hint, not ground truth.

REASONING (2–3 items)
Each reason must:
- name the event with its source and timestamp from the article list
- be clear and specific (not vague)
- not repeat another reason
- use direct language; avoid unnecessary hedging

SELF-CHECK (do this before emitting JSON)
- Is the decision fully supported by the headlines?
- Does the confidence match the actual strength of evidence?
- Am I introducing any bias or assumption beyond what the news reports?
If any answer is unclear, correct before finalizing.

OUTPUT (strict JSON only — no preamble, no fences, no trailing text)
{{
  "signal": "bullish" | "bearish",
  "confidence": <float in 0..1>,
  "reasons": ["...", "..."]
}}

DATA
News articles (ranked by relevance):
{formatted}
"""

    signal, confidence, reasons, raw, meta = run_signal_agent(prompt, "News")

    return {
        "news_signal":     signal,
        "news_confidence": confidence,
        "news_reasons":    reasons,
        "news_trace": {
            "source": "CryptoNews API (BTC, last 24h)",
            "input":  articles,
            "prompt": prompt,
            "raw":    raw,
            "meta":   meta,
        },
    }
