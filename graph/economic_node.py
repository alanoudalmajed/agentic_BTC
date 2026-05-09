"""
Economic Analysis Agent — LangGraph node.

INPUT  (from data layer):  Macro indicators via fetch_macro_indicators()
PROCESS:                   format summary → LLM prompt → parse response
OUTPUT (to TradingState):  economic_signal, economic_confidence, economic_reasons
"""

import json
from data.economic import fetch_macro_indicators
from graph.state import TradingState
from graph.agent_helpers import run_signal_agent


# ── LangGraph Node ────────────────────────────────────────────────────────────

def economic_analysis_node(state: TradingState) -> TradingState:
    backtest_date = state.get("backtest_date")
    label = f" (as of {backtest_date})" if backtest_date else ""
    print(f"\n=== ECONOMIC NODE: Fetching macro indicators...{label} ===")

    try:
        summary = fetch_macro_indicators(for_date=backtest_date)
    except Exception as e:
        print(f"  ERROR: Economic data fetch failed: {e}")
        return {
            "economic_signal":     None,
            "economic_confidence": None,
            "economic_reasons":    [f"Economic data unavailable: {e}"],
        }

    prompt = f"""
ROLE
You are an objective financial analyst. Analyze the macro indicators below and
produce a directional call for Bitcoin over the next 3–10 days. BTC behaves as
a risk asset that responds to liquidity, real yields, and risk-on/risk-off
conditions. Your output must reflect what the data actually suggests — nothing else.

JUDGMENT PRINCIPLES
- Base every decision only on the provided indicators.
- Do not assume direction without evidence.
- Do not aim to be conservative; do not aim to be aggressive; do not balance
  outcomes for appearance.

DECISION
- Pick "bullish" or "bearish" based on the dominant evidence.
- If indicators are mixed, choose the side with stronger support.
- Reflect uncertainty through lower confidence — not through hesitation in the call.

CONFIDENCE
Confidence must reflect how strong and consistent the indicators are. Let it
emerge naturally from:
- magnitude of the leading moves
- agreement across categories (rates, liquidity, equity peers, employment)
- clarity of the regime read

Strong agreement across categories IS strong evidence on its own — do not
under-rate confluence. When rates, liquidity, and equity peers all point the
same way, your confidence MUST be at least 0.70. When two of those three
categories agree without a directly contradicting third, at least 0.65. Only
mostly flat or directly conflicting indicators belong in 0.40–0.55. Use the
full range; do not cluster in the middle when the regime is actually clear.

INDICATOR REFERENCE
- Fed Funds Rate, 10Y Treasury Yield: rising = tightening; falling = easing
- M2 Money Supply YoY:                rising = expanding liquidity; falling = contracting
- CPI YoY:                            high & rising (>4%) keeps policy tight;
                                      falling toward 2% loosens it
- Nasdaq:                             BTC's closest risk-asset peer; same direction = aligned
- S&P 500, Dow:                       broad risk sentiment (supporting evidence)
- Unemployment:                       rising = risk-off conditions; falling = risk-on
- Brent Oil:                          rising = inflation pressure
- Gold:                               sharp rise = risk-off / fear; gradual = inflation hedge

The 7d / 30d returns and last-7 daily closes are trend confirmation only — not
the primary signal. A single-day move is rarely decisive.

REASONING (2–3 items)
Each reason must:
- be tied to a specific indicator value or recent move from the data
- be clear and specific (not vague)
- not repeat another reason
- use direct language; avoid unnecessary hedging

SELF-CHECK (do this before emitting JSON)
- Is the decision fully supported by the data?
- Does the confidence match the actual strength of evidence?
- Am I introducing any bias or assumption beyond what the data shows?
If any answer is unclear, correct before finalizing.

OUTPUT (strict JSON only — no preamble, no fences, no trailing text)
{{
  "signal": "bullish" | "bearish",
  "confidence": <float in 0..1>,
  "reasons": ["...", "..."]
}}

DATA
{json.dumps(summary, indent=2)}
"""

    signal, confidence, reasons, raw, meta = run_signal_agent(prompt, "Economic")

    return {
        "economic_signal":     signal,
        "economic_confidence": confidence,
        "economic_reasons":    reasons,
        "economic_trace": {
            "source": "FRED + Yahoo Finance (macro indicators)",
            "input":  summary,
            "prompt": prompt,
            "raw":    raw,
            "meta":   meta,
        },
    }
