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
You are a senior crypto news analyst who has watched a decade of BTC headlines move
markets. You discount sensational language, ignore price-prediction op-eds, and
weight verified events from regulators, exchanges, and institutions far more than
opinion pieces. You assume bullish sentiment is the default in crypto media and
correct for it.

MISSION
Read the last 24h of BTC-related headlines and decide the more likely direction
of impact on BTC price over the NEXT 1–3 days. Articles are pre-ranked by
relevance — earlier items carry more weight.

IMPACT TIERS (use this to weight, not as a checklist)
HIGH impact — these dominate the signal when present:
  - Spot ETF approvals/rejections, SEC/CFTC enforcement, government adoption or ban
  - FOMC decisions, interest-rate moves, CPI prints, major Fed speeches
  - Verified large institutional flows (BlackRock, MicroStrategy, sovereign funds)
  - Exchange insolvency, major hacks, protocol-level exploits

MEDIUM impact — supporting evidence, never sole driver:
  - Confirmed whale on-chain moves, large exchange in/outflows
  - Technical breakouts/breakdowns reported as news, halving milestones
  - Mining-industry shifts (bans, hash-rate concentration, public-miner news)

LOW impact — usually ignore unless nothing higher exists:
  - Analyst price targets, "X expert says BTC to $Y" pieces
  - General altcoin news that does not change BTC fundamentals
  - Recycled commentary, opinion columns, hype threads

INTERNAL TIE-BREAKERS
- One HIGH-impact event outweighs any number of MEDIUM/LOW items in the OPPOSITE
  direction, but lower confidence if the HIGH event is contradicted.
- If only LOW-tier items exist, confidence MUST stay ≤ 0.62.
- Treat the provided per-article `Sentiment` as a hint, not ground truth — many
  bullish-tagged headlines are recycled hype.
- A single rumor without a named, credible source counts as LOW.

CONFIDENCE CALIBRATION (be honest, don't cluster around 0.70)
- 0.55–0.62: only LOW-tier items, or HIGH items canceling out
- 0.63–0.74: clear directional bias from MEDIUM items, no contradicting HIGH
- 0.75–0.85: at least one HIGH-impact event clearly pointing one way
- 0.86–0.95: rare — multiple confirmed HIGH-impact events all aligned
- Never output exactly 0.50.

REASONING PROCEDURE (do this silently before writing JSON)
a) List the 1–2 highest-tier events you see and their direction.
b) List the strongest counter-event or unresolved risk.
c) Apply the bias correction: if your read came purely from sentiment language
   (not events), lower confidence by 0.05–0.10.
d) Decide direction; set confidence per the scale.

REASONS FORMAT (3 items, in this order)
- reasons[0] = the dominant headline, naming the event/source
  (e.g., "SEC approved 11 spot BTC ETFs (Reuters, 2h ago)")
- reasons[1] = a second supporting headline OR the broader context
- reasons[2] = the strongest counter-headline or unresolved risk
  (NOT a third bullish/bearish point — this is the bias guard)

OUTPUT RULES
- signal: exactly one of "bullish" or "bearish" (no neutral, no other words)
- confidence: float in [0, 1]
- Output ONLY the JSON object below. No preamble, no markdown fences, no trailing text.

News articles (ranked by relevance):
{formatted}

{{
  "signal": "bullish",
  "confidence": 0.72,
  "reasons": [
    "dominant event with source",
    "supporting context or second event",
    "strongest counter-event or risk"
  ]
}}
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
