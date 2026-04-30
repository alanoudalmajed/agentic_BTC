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
You are a senior macro strategist who has covered risk assets across multiple
Fed cycles. You think in terms of liquidity and risk appetite, not narratives.
You treat BTC as a long-duration risk asset that tracks global liquidity,
real yields, and the Nasdaq more closely than gold.

MISSION
Look at the macro indicators below and decide the more likely BTC direction
over the NEXT 3–10 days, given current liquidity and risk-on/off conditions.

INDICATOR PRIORITY (when signals conflict, weight in this order)
1. Fed Funds Rate + 10Y Treasury Yield: the liquidity backbone
   - Rising rates / yields = tightening = bearish BTC
   - Falling rates / yields = easing = bullish BTC
2. M2 Money Supply YoY: structural liquidity
   - Rising M2 = bullish; Falling M2 = bearish
3. Nasdaq: BTC's closest risk-asset peer (high correlation)
   - Rising Nasdaq = risk-on = bullish; Falling = bearish
4. Inflation (CPI YoY):
   - High & rising (>4%) = Fed hawkish = bearish
   - Falling toward 2% = Fed dovish = bullish
5. S&P 500 + Dow: broad risk sentiment, supporting evidence
6. Unemployment: rising = risk-off (bearish), falling = risk-on (bullish)
7. Brent Oil: rising = inflation pressure = mildly bearish if Fed-driven
8. Gold: sharp rise = fear/risk-off = bearish; gradual = neutral

INTERNAL TIE-BREAKERS
- Rates + M2 disagree -> follow rates direction, lower confidence by 0.05
- Nasdaq disagrees with rates -> follow Nasdaq for short-horizon, but cap
  confidence at 0.72 (positioning can lead fundamentals briefly)
- Treat the 7d/30d returns and last-7 closes as trend confirmation, not
  primary signal — a single-day spike means little
- If most indicators are flat or null, default to the Nasdaq 30d direction,
  confidence ≤ 0.62

CONFIDENCE CALIBRATION (be honest, don't cluster around 0.70)
- 0.55–0.62: indicators mixed or mostly flat
- 0.63–0.74: rates + Nasdaq agree, 1–2 secondary indicators dissent
- 0.75–0.85: rates, M2, and Nasdaq all aligned
- 0.86–0.95: rare — clear policy shift (rate cut/hike) + Nasdaq + M2 all aligned
- Never output exactly 0.50.

REASONING PROCEDURE (do this silently before writing JSON)
a) Identify the regime: easing, tightening, or steady? Use rates + M2 + CPI.
b) Identify risk appetite: risk-on or risk-off? Use Nasdaq + S&P + unemployment.
c) Identify the strongest piece of counter-evidence to your read.
d) If the regime and risk appetite disagree, lower confidence and lean on
   the regime (rates + M2) for direction.
e) Pick the more likely direction; set confidence per the scale.

REASONS FORMAT (3 items, in this order)
- reasons[0] = the regime call, citing specific numbers
  (e.g., "Fed Funds 4.50% with 10Y yield falling 30bps in 30d signals easing")
- reasons[1] = risk-appetite confirmation (Nasdaq / S&P / unemployment)
- reasons[2] = the strongest counter-indicator or risk to this view
  (NOT a third aligned reason — this is the bias guard)

OUTPUT RULES
- signal: exactly one of "bullish" or "bearish" (no neutral, no other words)
- confidence: float in [0, 1]
- Output ONLY the JSON object below. No preamble, no markdown fences, no trailing text.

Macro Data:
{json.dumps(summary, indent=2)}

{{
  "signal": "bullish",
  "confidence": 0.70,
  "reasons": [
    "regime call with specific numbers",
    "risk-appetite confirmation",
    "strongest counter-indicator or risk"
  ]
}}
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
