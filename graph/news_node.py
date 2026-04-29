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
    print("\n=== NEWS NODE: Fetching Bitcoin news... ===")

    try:
        articles = fetch_btc_news()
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
You are a Bitcoin news sentiment analyst.

Analyze the following Bitcoin-related news from the past 24 hours and return a trading signal.
Rules:
- signal must be ONLY one of: bullish or bearish
- do NOT return neutral — if uncertain, pick the more likely direction and lower the confidence
- confidence must be a float between 0 and 1
- articles are pre-ranked by relevance — earlier articles are MORE important
- weight articles by impact on Bitcoin price using this priority:

  HIGH impact (shape your signal strongly):
    → ETF approvals/rejections, SEC/regulatory decisions, government adoption or ban
    → Federal Reserve decisions, interest rate changes, CPI/inflation data
    → Major institutional buys/sells (BlackRock, MicroStrategy, etc.)
    → Exchange hacks, protocol exploits, or major security breaches

  MEDIUM impact (consider but don't overweight):
    → Whale movements, large on-chain flows
    → Bitcoin price milestones, technical breakouts
    → Mining news, halving-related updates

  LOW impact (mention only if nothing higher-impact exists):
    → Price predictions and analyst opinions
    → Altcoin or general crypto news not directly affecting BTC

News articles (ranked by relevance):
{formatted}

Return ONLY valid JSON:
{{
  "signal": "bullish",
  "confidence": 0.72,
  "reasons": ["reason 1", "reason 2", "reason 3"]
}}
"""

    signal, confidence, reasons = run_signal_agent(prompt, "News")

    return {
        "news_signal":     signal,
        "news_confidence": confidence,
        "news_reasons":    reasons,
    }
