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
    print("\n=== ECONOMIC NODE: Fetching macro indicators... ===")

    try:
        summary = fetch_macro_indicators()
    except Exception as e:
        print(f"  ERROR: Economic data fetch failed: {e}")
        return {
            "economic_signal":     None,
            "economic_confidence": None,
            "economic_reasons":    [f"Economic data unavailable: {e}"],
        }

    prompt = f"""
You are a Bitcoin macro-economic analyst agent.

Analyze the following macro indicators and return a trading signal for Bitcoin TODAY.
Indicators explained:

Market Prices (with 7d/30d % returns and last 7 daily closes for trend analysis):
- Dow Jones  : US blue-chip stocks. Rising = risk-on = bullish BTC.
- Nasdaq     : Tech-heavy index. Highly correlated with BTC. Rising = bullish.
- S&P 500    : Broad US market. Rising = risk-on = bullish BTC. Falling = risk-off = bearish.
- Brent Oil  : Energy prices. Rising oil = inflation risk = can be bearish BTC if Fed tightens.
- Gold       : Safe-haven. Sharp rise = fear = bearish BTC. Gradual rise = inflation hedge = neutral to bullish.

Macro Rates (from FRED — official US government data):
- Inflation Rate (CPI YoY): High (>4%) = Fed may raise rates = bearish BTC.
                             Falling = Fed may cut = bullish BTC.
- Interest Rate (Fed Funds): High = money flows to bonds/cash, away from BTC = bearish.
                             Falling = liquidity flows into risk assets = bullish BTC.
- Unemployment Rate:        Rising = economic weakness = risk-off = bearish BTC.
                             Falling = strong economy = risk-on = bullish BTC.
- M2 Money Supply (YoY):   Rising M2 = more liquidity in system = bullish BTC.
                             Falling M2 = tightening liquidity = bearish BTC.
- 10Y Treasury Yield:       Rising yield = bonds attractive, less reason to hold BTC = bearish.
                             Falling yield = bonds less attractive, flows to risk assets = bullish BTC.

Rules:
- signal must be ONLY one of: bullish or bearish
- do NOT return neutral — if uncertain, pick the more likely direction and lower the confidence
- confidence must be a float between 0 and 1
- weigh all indicators together — look for agreement or conflict between them

Macro Data:
{json.dumps(summary, indent=2)}

Return ONLY valid JSON:
{{
  "signal": "bullish",
  "confidence": 0.70,
  "reasons": ["reason 1", "reason 2", "reason 3"]
}}
"""

    signal, confidence, reasons = run_signal_agent(prompt, "Economic")

    return {
        "economic_signal":     signal,
        "economic_confidence": confidence,
        "economic_reasons":    reasons,
    }
